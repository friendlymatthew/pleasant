use crate::{
    expr::{Expr, IntoExpr},
    ir::{Graph, NodeId},
    types::GpuType,
};

/// translate every expression root in a scalar, tuple or array
pub trait Remap: Sized {
    fn remap(&self, id: &mut impl FnMut(NodeId) -> NodeId) -> Self;
}

impl Remap for NodeId {
    fn remap(&self, id: &mut impl FnMut(NodeId) -> NodeId) -> Self {
        id(*self)
    }
}

impl<T: Remap, const N: usize> Remap for [T; N] {
    fn remap(&self, id: &mut impl FnMut(NodeId) -> NodeId) -> Self {
        self.each_ref().map(|item| item.remap(id))
    }
}

pub trait Shape {
    type Ids: Remap;
    type View<'a>;

    fn view<'a>(graph: &'a Graph, ids: &Self::Ids) -> Self::View<'a>;
}

pub trait IntoShape {
    type Shape: Shape;

    fn into_ids(self, graph: &Graph) -> <Self::Shape as Shape>::Ids;
}

impl<T: GpuType> Shape for T {
    type Ids = NodeId;
    type View<'a> = Expr<'a, T>;

    fn view<'a>(graph: &'a Graph, id: &NodeId) -> Expr<'a, T> {
        Expr::from_id(graph, *id)
    }
}

impl<T: GpuType> IntoShape for Expr<'_, T> {
    type Shape = T;

    fn into_ids(self, graph: &Graph) -> NodeId {
        self.into_expr(graph).id()
    }
}

impl<T: Shape, const N: usize> Shape for [T; N] {
    type Ids = [T::Ids; N];
    type View<'a> = [T::View<'a>; N];

    fn view<'a>(graph: &'a Graph, ids: &Self::Ids) -> Self::View<'a> {
        ids.each_ref().map(|id| T::view(graph, id))
    }
}

impl<T: IntoShape, const N: usize> IntoShape for [T; N] {
    type Shape = [T::Shape; N];

    fn into_ids(self, graph: &Graph) -> <Self::Shape as Shape>::Ids {
        self.map(|value| value.into_ids(graph))
    }
}

macro_rules! impl_tuples {
    () => {};
    ($first:ident:$head:ident $(, $rest:ident:$tail:ident)*) => {
        impl<$first: Remap, $($rest: Remap),*> Remap for ($first, $($rest,)*) {
            fn remap(&self, id: &mut impl FnMut(NodeId) -> NodeId) -> Self {
                let ($head, $($tail,)*) = self;
                ($head.remap(id), $($tail.remap(id),)*)
            }
        }

        impl<$first: Shape, $($rest: Shape),*> Shape for ($first, $($rest,)*) {
            type Ids = ($first::Ids, $($rest::Ids,)*);
            type View<'a> = ($first::View<'a>, $($rest::View<'a>,)*);

            fn view<'a>(graph: &'a Graph, ids: &Self::Ids) -> Self::View<'a> {
                let ($head, $($tail,)*) = ids;
                ($first::view(graph, $head), $($rest::view(graph, $tail),)*)
            }
        }

        impl<$first: IntoShape, $($rest: IntoShape),*> IntoShape for ($first, $($rest,)*) {
            type Shape = ($first::Shape, $($rest::Shape,)*);

            fn into_ids(self, graph: &Graph) -> <Self::Shape as Shape>::Ids {
                let ($head, $($tail,)*) = self;
                ($head.into_ids(graph), $($tail.into_ids(graph),)*)
            }
        }

        impl_tuples!($($rest:$tail),*);
    };
}

impl_tuples!(A:a, B:b, C:c, D:d, E:e, F:f, G:g, H:h, I:i, J:j, K:k, L:l);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nested_views_reuse_every_node() {
        type Nested = ([(u32, bool); 2], (bool,));

        let graph = Graph::new();

        let x = graph.input::<u32>(0);
        let y = graph.input::<u32>(1);

        let flag = x.lt(y);

        let ids = ([(x, flag), (y, flag)], (flag,)).into_ids(&graph);
        let view = Nested::view(&graph, &ids);

        assert_eq!(view.into_ids(&graph), ids);
        assert_eq!(graph.len(), 3);
    }

    #[test]
    #[should_panic(expected = "cannot combine expressions from different graphs")]
    fn rejects_foreign_node_in_nested_output() {
        let graph = Graph::new();
        let other = Graph::new();

        let x = graph.input::<u32>(0);
        let y = other.input::<u32>(0);

        (x, [x, y]).into_ids(&graph);
    }
}
