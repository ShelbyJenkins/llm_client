use dioxus::prelude::*;

use crate::page::Page;

#[component]
pub fn Missing() -> Element {
    rsx! {
        section { id: "missing",
            div {
                h1 { "This page doesn’t exist" }
                p {
                    "Go to the "
                    a { href: Page::Overview.address(), "Overview" }
                    " or pick a page from the menu."
                }
            }
        }
    }
}
