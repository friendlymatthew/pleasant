use std::cell::RefCell;

use crate::{
    expr::Expr,
    shape::Remap,
    types::{GpuType, Type},
};

#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash)]
#[allow(missing_docs, reason = "internal GpuStruct derive support")]
pub struct NodeId(u32);

impl NodeId {
    pub(crate) fn index(self) -> usize {
        self.0 as usize
    }
}

#[derive(Debug, Clone, PartialEq)]
#[allow(missing_docs, reason = "internal GpuStruct derive support")]
pub enum Lit {
    Struct(Type, Vec<Lit>),
    Bool(bool),
    U32(u32),
    I32(i32),
    F32(f32),
}

impl From<bool> for Lit {
    fn from(value: bool) -> Self {
        Self::Bool(value)
    }
}

impl From<u8> for Lit {
    fn from(value: u8) -> Self {
        Self::U32(value.into())
    }
}
impl From<u16> for Lit {
    fn from(value: u16) -> Self {
        Self::U32(value.into())
    }
}

impl From<u32> for Lit {
    fn from(value: u32) -> Self {
        Self::U32(value)
    }
}

impl From<i32> for Lit {
    fn from(value: i32) -> Self {
        Self::I32(value)
    }
}

impl From<f32> for Lit {
    fn from(value: f32) -> Self {
        Self::F32(value)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BinOp {
    Add,
    Sub,
    Mul,
    Div,
    Rem,
    BitAnd,
    BitOr,
    BitXor,
    Shl,
    Shr,
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
    And,
    Or,
    Min,
    Max,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum UnOp {
    Neg,
    Abs,
    BitNot,
    Popcnt,
    Clz,
    Ctz,
    BitRev,
    Not,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Node {
    Field(NodeId, usize),
    Construct(Vec<NodeId>),
    Arg(u32),
    Load {
        length: NodeId,
        index: NodeId,
        // compacted positions are already in bounds
        fallback: Option<NodeId>,
    },
    Index,
    Lit(Lit),
    Cast {
        arg: NodeId,
    },
    Unary {
        op: UnOp,
        arg: NodeId,
    },
    Binary {
        op: BinOp,
        lhs: NodeId,
        rhs: NodeId,
    },
    Select {
        cond: NodeId,
        accept: NodeId,
        reject: NodeId,
    },
}

impl Node {
    fn map_operands(self, mut map: impl FnMut(NodeId) -> NodeId) -> Self {
        match self {
            Self::Field(base, index) => Self::Field(map(base), index),
            Self::Construct(mut fields) => {
                for id in &mut fields {
                    *id = map(*id);
                }

                Self::Construct(fields)
            }
            Self::Arg(_) | Self::Index | Self::Lit(_) => self,
            Self::Load {
                length,
                index,
                fallback,
            } => Self::Load {
                length: map(length),
                index: map(index),
                fallback: fallback.map(map),
            },
            Self::Cast { arg } => Self::Cast { arg: map(arg) },
            Self::Unary { op, arg } => Self::Unary { op, arg: map(arg) },
            Self::Binary { op, lhs, rhs } => Self::Binary {
                op,
                lhs: map(lhs),
                rhs: map(rhs),
            },
            Self::Select {
                cond,
                accept,
                reject,
            } => Self::Select {
                cond: map(cond),
                accept: map(accept),
                reject: map(reject),
            },
        }
    }

    /// Visits operands in argument order, including repeated uses of the same node.
    pub fn for_each_operand(&self, mut visit: impl FnMut(NodeId)) {
        match self {
            Self::Construct(fields) => return fields.iter().copied().for_each(visit),
            Self::Lit(_) => return,
            _ => {}
        }

        self.clone().map_operands(|id| {
            visit(id);
            id
        });
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct TypedNode {
    pub ty: Type,
    pub node: Node,
}

#[derive(Debug, Default, Clone)]
#[allow(missing_docs, reason = "internal GpuStruct derive support")]
pub struct Graph {
    nodes: RefCell<Vec<TypedNode>>,
}

#[allow(missing_docs, reason = "internal GpuStruct derive support")]
impl Graph {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn push_node(&self, node: TypedNode) -> NodeId {
        let mut nodes = self.nodes.borrow_mut();

        let new_id = u32::try_from(nodes.len()).expect("ir node limit exceeded");
        nodes.push(node);

        NodeId(new_id)
    }

    // projecting a constructor bypasses it, so unused fields disappear during reachability
    pub(crate) fn get_struct_field(&self, base: NodeId, index: usize) -> NodeId {
        let (ty, node) = {
            let nodes = self.nodes.borrow();
            let value = &nodes[base.index()];

            let Type::Struct(types) = value.ty else {
                unreachable!("get_struct_field is indexing a non struct type")
            };

            let node = match &value.node {
                Node::Construct(fields) => return fields[index],
                Node::Lit(Lit::Struct(_, fields)) => Node::Lit(fields[index].clone()),
                _ => Node::Field(base, index),
            };

            (types[index], node)
        };

        self.push_node(TypedNode { ty, node })
    }

    // wgsl select and comparisons operate on scalars, so lower records field by field
    pub(crate) fn select(&self, ty: Type, cond: NodeId, accept: NodeId, reject: NodeId) -> Node {
        match ty {
            Type::Struct(fields) => Node::Construct(
                fields
                    .iter()
                    .enumerate()
                    .map(|(i, &ty)| {
                        let node = Node::Select {
                            cond,
                            accept: self.get_struct_field(accept, i),
                            reject: self.get_struct_field(reject, i),
                        };

                        self.push_node(TypedNode { ty, node })
                    })
                    .collect(),
            ),
            _ => Node::Select {
                cond,
                accept,
                reject,
            },
        }
    }

    pub(crate) fn compare(&self, ty: Type, op: BinOp, lhs: NodeId, rhs: NodeId) -> NodeId {
        let binary = |op, lhs, rhs| {
            self.push_node(TypedNode {
                ty: Type::Bool,
                node: Node::Binary { op, lhs, rhs },
            })
        };

        let Type::Struct(fields) = ty else {
            return binary(op, lhs, rhs);
        };

        let join = if op == BinOp::Eq {
            BinOp::And
        } else {
            BinOp::Or
        };

        (0..fields.len())
            .map(|i| {
                binary(
                    op,
                    self.get_struct_field(lhs, i),
                    self.get_struct_field(rhs, i),
                )
            })
            .reduce(|a, b| binary(join, a, b))
            .expect("nonempty struct")
    }

    // accessing a node via NodeId should never fail
    // if:
    //  1. only Graph can construct a NodeId
    //  2. nodes are never deleted
    //  3. every node id is used with its respective graph
    pub fn get_node(&self, id: NodeId) -> TypedNode {
        self.nodes.borrow()[id.index()].clone()
    }

    /// Visits nodes in insertion order, excluding any appended after iteration starts.
    pub fn iter(&self) -> impl Iterator<Item = (NodeId, TypedNode)> + '_ {
        (0..self.len()).map(|index| {
            let id = NodeId(index as u32);
            (id, self.get_node(id))
        })
    }

    /// Import reachable nodes using the merged binding slots.
    pub(crate) fn import<R: Remap>(&self, other: &Graph, roots: &R, slots: &[usize]) -> R {
        self.import_with(other, roots, |node| match node {
            Node::Arg(index) => Node::Arg(slots[index as usize] as u32),
            node => node,
        })
    }

    pub(crate) fn import_with<R: Remap>(
        &self,
        other: &Graph,
        roots: &R,
        mut rewrite: impl FnMut(Node) -> Node,
    ) -> R {
        let live = other.reachable_roots(roots);
        let mut ids = vec![None; live.len()];

        for (id, mut item) in other.iter() {
            if !live[id.index()] {
                continue;
            }
            let node = item
                .node
                .map_operands(|arg| ids[arg.index()].expect("operand precedes user"));
            item.node = rewrite(node);

            ids[id.index()] = Some(self.push_node(item));
        }
        roots.remap(&mut |root| ids[root.index()].expect("root was imported"))
    }

    #[cfg(test)]
    /// Marks the root and all its dependencies in a graph-sized mask.
    /// The root must belong to this graph.
    pub fn reachable(&self, root: NodeId) -> Vec<bool> {
        self.reachable_roots(&root)
    }

    pub(crate) fn reachable_roots(&self, roots: &impl Remap) -> Vec<bool> {
        let nodes = self.nodes.borrow();
        let mut reachable = vec![false; nodes.len()];
        let mut end = 0;
        roots.remap(&mut |id| {
            end = end.max(id.index() + 1);
            reachable[id.index()] = true;
            id
        });

        // operands precede their consumers, so one reverse pass suffices
        for i in (0..end).rev() {
            if reachable[i] {
                nodes[i].node.for_each_operand(|operand| {
                    reachable[operand.index()] = true;
                });
            }
        }

        reachable
    }

    pub fn len(&self) -> usize {
        self.nodes.borrow().len()
    }

    pub fn is_empty(&self) -> bool {
        self.nodes.borrow().is_empty()
    }

    pub fn index(&self) -> Expr<'_, u32> {
        Expr::new(self, Node::Index)
    }

    pub fn input<T: GpuType>(&self, index: u32) -> Expr<'_, T> {
        Expr::new(self, Node::Arg(index))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn index_is_an_independent_unsigned_leaf() {
        let graph = Graph::new();
        let _input = graph.input::<i32>(0);
        let index = graph.index();

        let node = graph.get_node(index.id());

        assert_eq!(node.ty, Type::U32);
        assert_eq!(node.node, Node::Index);
        assert_eq!(graph.reachable(index.id()), [false, true]);
    }

    #[test]
    fn iter_preserves_insertion_order_and_initial_length() {
        let graph = Graph::new();
        assert_eq!(graph.iter().next(), None);

        let arg = TypedNode {
            ty: Type::U32,
            node: Node::Arg(0),
        };
        let x = graph.push_node(arg.clone());

        let negated = TypedNode {
            ty: Type::U32,
            node: Node::Unary {
                op: UnOp::BitNot,
                arg: x,
            },
        };
        let y = graph.push_node(negated.clone());

        let iter = graph.iter();
        graph.push_node(arg.clone());

        assert_eq!(iter.collect::<Vec<_>>(), [(x, arg), (y, negated)]);
        assert_eq!(graph.iter().count(), 3);
    }

    #[test]
    fn reachable_skips_unused_branch() {
        let graph = Graph::new();
        let push = |node| {
            graph.push_node(TypedNode {
                ty: Type::U32,
                node,
            })
        };

        let x = push(Node::Arg(0));
        let two = push(Node::Lit(Lit::U32(2)));
        push(Node::Binary {
            op: BinOp::Mul,
            lhs: x,
            rhs: two,
        });

        let bias = push(Node::Lit(Lit::U32(42)));
        let sum = push(Node::Binary {
            op: BinOp::Add,
            lhs: x,
            rhs: bias,
        });

        let scale = push(Node::Lit(Lit::U32(4)));
        let root = push(Node::Binary {
            op: BinOp::Mul,
            lhs: sum,
            rhs: scale,
        });

        assert_eq!(
            graph.reachable(root),
            [true, false, false, true, true, true, true]
        );
    }

    #[test]
    fn reachable_includes_shared_dependencies_and_skips_later_nodes() {
        let graph = Graph::new();
        let push = |node| {
            graph.push_node(TypedNode {
                ty: Type::U32,
                node,
            })
        };

        let x = push(Node::Arg(0));
        let shared = push(Node::Unary {
            op: UnOp::BitNot,
            arg: x,
        });

        let root = push(Node::Binary {
            op: BinOp::Add,
            lhs: shared,
            rhs: shared,
        });

        push(Node::Unary {
            op: UnOp::Popcnt,
            arg: root,
        });

        let mut operands = Vec::new();
        graph
            .get_node(root)
            .node
            .for_each_operand(|id| operands.push(id));

        assert_eq!(operands, [shared, shared]);
        assert_eq!(graph.reachable(root), [true, true, true, false]);
        assert_eq!(graph.reachable(x), [true, false, false, false]);
    }

    #[test]
    fn select_visits_condition_and_both_branches_in_order() {
        let graph = Graph::new();

        let cond = graph.push_node(TypedNode {
            ty: Type::Bool,
            node: Node::Arg(0),
        });

        let accept = graph.push_node(TypedNode {
            ty: Type::U32,
            node: Node::Arg(1),
        });

        let reject = graph.push_node(TypedNode {
            ty: Type::U32,
            node: Node::Lit(Lit::U32(0)),
        });

        let select = Node::Select {
            cond,
            accept,
            reject,
        };
        let root = graph.push_node(TypedNode {
            ty: Type::U32,
            node: select.clone(),
        });

        let mut operands = Vec::new();
        select.for_each_operand(|id| operands.push(id));

        assert_eq!(operands, [cond, accept, reject]);
        assert_eq!(graph.reachable(root), [true; 4]);
    }
}
