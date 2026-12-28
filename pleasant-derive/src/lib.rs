use proc_macro::TokenStream;
use quote::{format_ident, quote};
use syn::{Data, DeriveInput, Error, Fields, parse_macro_input};

#[proc_macro_derive(GpuStruct)]
pub fn derive(input: TokenStream) -> TokenStream {
    expand(parse_macro_input!(input as DeriveInput))
        .unwrap_or_else(|error| error.into_compile_error().into())
}

fn expand(input: DeriveInput) -> syn::Result<TokenStream> {
    let name = &input.ident;
    let vis = &input.vis;
    let view = format_ident!("__PleasantFieldsFor{name}");

    let mut repr_c = false;

    for attr in input
        .attrs
        .iter()
        .filter(|attr| attr.path().is_ident("repr"))
    {
        let repr = attr.parse_args::<syn::Ident>()?;

        if repr != "C" {
            return Err(Error::new_spanned(attr, "GpuStruct requires #[repr(C)]"));
        }

        repr_c = true;
    }

    if !repr_c || !input.generics.params.is_empty() {
        return Err(Error::new_spanned(
            name,
            "GpuStruct requires a non-generic #[repr(C)] struct",
        ));
    }

    let Data::Struct(data) = input.data else {
        return Err(Error::new_spanned(name, "expected a struct"));
    };

    let Fields::Named(fields) = data.fields else {
        return Err(Error::new_spanned(name, "expected named fields"));
    };

    let count = fields.named.len();

    if count == 0 {
        return Err(Error::new_spanned(name, "expected at least one field"));
    }

    let names: Vec<_> = fields
        .named
        .iter()
        .map(|f| f.ident.as_ref().unwrap())
        .collect();
    let types: Vec<_> = fields.named.iter().map(|f| &f.ty).collect();
    let visibility: Vec<_> = fields.named.iter().map(|f| &f.vis).collect();

    let indices: Vec<_> = (0..count).collect();
    let args: Vec<_> = indices.iter().map(|i| format_ident!("field_{i}")).collect();

    Ok(quote! {
        const _: () = {
            fn check_fields(value: &#name) {
                fn check<T: ::pleasant::__private::StructField>(_: &T) {}

                #(check(&value.#names);)*
            }

            let _ = check_fields;

            ::core::assert!(::core::mem::size_of::<#name>() == 4 * #count);
            ::core::assert!(::core::mem::align_of::<#name>() == 4);
        };

        // safety: the sealed field types are pod and the checked c layout has no padding
        unsafe impl ::pleasant::__private::Zeroable for #name {}
        unsafe impl ::pleasant::__private::Pod for #name {}

        impl ::pleasant::StorageType for #name {}
        impl ::pleasant::__private::Struct for #name {}

        #[doc(hidden)]
        #[derive(Clone, Copy, Debug)]
        #vis struct #view<'a> {
            #(#visibility #names: ::pleasant::Expr<'a, #types>),*
        }

        impl ::pleasant::__private::GpuType for #name {
            const TYPE: ::pleasant::__private::Type = ::pleasant::__private::Type::Struct(
                &[#(<#types as ::pleasant::__private::GpuType>::TYPE),*]
            );
            type Fields<'a> = #view<'a>;

            fn fields(graph: &::pleasant::__private::Graph, id: ::pleasant::__private::NodeId)
                -> Self::Fields<'_> {
                #view { #(#names: ::pleasant::Expr::__field(graph, id, #indices)),* }
            }
        }

        impl ::core::convert::From<#name> for ::pleasant::__private::Lit {
            fn from(value: #name) -> Self {
                Self::Struct(<#name as ::pleasant::__private::GpuType>::TYPE,
                    ::std::vec![#(value.#names.into()),*])
            }
        }

        impl #name {
            /// Construct a symbolic value in field order using at least one expression.
            #[allow(clippy::too_many_arguments)]
            #vis fn expr<'a>(#(#args: impl ::pleasant::__private::IntoExpr<'a, #types>),*)
                -> ::pleasant::Expr<'a, Self> {
                use ::pleasant::__private::IntoExpr;

                let graph = None #(.or_else(|| #args.__graph()))*
                    .expect("use a struct literal when all fields are constants");

                ::pleasant::Expr::__construct(graph, ::std::vec![
                    #(#args.into_expr(graph).__operand(graph)),*
                ])
            }
        }
    }
    .into())
}
