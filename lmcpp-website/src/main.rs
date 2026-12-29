//! lmcpp Website
//! =============
//!
//! On the computer that builds the site, this program writes every page into a file of its
//! own. In the browser it takes over the pages that react to the visitor, and the others
//! load no program at all.
//!
//! Use Dioxus CLI 0.7.10 to match the Dioxus version in Cargo.lock.
//! ```text
//! cargo run              builds the website, with `dx`
//! cargo run -- publish   builds it and puts it on the branch `gh-pages` on GitHub
//! ```

mod alternatives;
mod compare;
mod get;
mod llama_server;
mod missing;
mod needs;
mod overview;
mod page;
mod results;
#[cfg(not(target_arch = "wasm32"))]
mod site;
mod speed;

#[cfg(target_arch = "wasm32")]
fn main() {
    dioxus::launch(page::InBrowser);
}

#[cfg(not(target_arch = "wasm32"))]
fn main() -> std::io::Result<()> {
    let publish = match std::env::args().nth(1).as_deref() {
        None => false,
        Some("publish") => true,
        Some(other) => panic!("`{other}` is not `publish`"),
    };

    let site = site::Site::build()?;
    println!("Built {}", site.folder.display());
    if publish {
        site.publish();
        println!("Published to gh-pages");
    }
    Ok(())
}
