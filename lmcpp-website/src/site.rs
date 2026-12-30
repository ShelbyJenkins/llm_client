use std::{
    env, fs, io,
    path::{Path, PathBuf},
    process::{Command, Stdio},
};

use dioxus::prelude::*;

use crate::page::{Layout, LayoutProps, Page};

/// The finished website, in the folder where `dx` builds it.
pub struct Site {
    pub folder: PathBuf,
}

impl Site {
    const CRATE: &str = env!("CARGO_MANIFEST_DIR");

    pub fn build() -> io::Result<Self> {
        let folder = Path::new(Self::CRATE).join("target/dx/lmcpp-website/release/web/public");
        // `dx` leaves the files of earlier builds there.
        if folder.exists() {
            fs::remove_dir_all(&folder)?;
        }
        let built = Command::new("dx")
            .args(["build", "--web", "--release"])
            .current_dir(Self::CRATE)
            .env_remove("CARGO_TARGET_DIR")
            .status()
            .expect("`dx`, the Dioxus CLI, should be installed");
        assert!(built.success(), "`dx build` failed");

        let site = Self { folder };
        site.write_pages()?;
        site.blank_paths()?;
        // Without it, GitHub Pages runs Jekyll over the files.
        fs::write(site.folder.join(".nojekyll"), "")?;
        Ok(site)
    }

    /// Replaces the branch `gh-pages`, which GitHub Pages serves, with one commit.
    pub fn publish(&self) {
        let source = self.git(&["rev-parse", "--short", "HEAD"]);
        self.git(&["add", "--all"]);
        let tree = self.git(&["write-tree"]);
        let message = format!("Publish website from {source}");
        let commit = self.git(&["commit-tree", &tree, "-m", &message]);
        let branch = format!("{commit}:refs/heads/gh-pages");
        self.git(&["push", "--quiet", "--force", "origin", &branch]);
    }

    fn write_pages(&self) -> io::Result<()> {
        let template = fs::read_to_string(self.folder.join("index.html"))?;
        for page in Page::IN_MENU {
            let folder = self.folder.join(page.folder());
            fs::create_dir_all(&folder)?;
            fs::write(folder.join("index.html"), Self::write_page(&template, page))?;
        }
        // GitHub Pages shows this file for every address that it doesn't know.
        fs::write(
            self.folder.join("404.html"),
            Self::write_page(&template, Page::Missing),
        )
    }

    fn write_page(template: &str, page: Page) -> String {
        const EMPTY: &str = r#"<div id="written"></div>"#;
        const TITLE: &str = "<title>lmcpp: run llama.cpp from Rust</title>";
        const HOST: &str = "https://shelbyjenkins.github.io";
        for part in [EMPTY, TITLE] {
            assert!(template.contains(part), "no {part} in index.html");
        }

        let (title, description) = (page.title(), page.description());
        let address = format!("{HOST}{}", page.address());
        let image = format!("{HOST}{}share.png", Page::Overview.address());
        let head = dioxus::ssr::render_element(rsx! {
            title { {title} }
            meta { name: "description", content: description }
            if page == Page::Missing {
                meta { name: "robots", content: "noindex" }
            } else {
                link { rel: "canonical", href: "{address}" }
                // What other sites show for a link to this page.
                meta { property: "og:type", content: "website" }
                meta { property: "og:site_name", content: "lmcpp" }
                meta { property: "og:title", content: title }
                meta { property: "og:description", content: description }
                meta { property: "og:url", content: "{address}" }
                meta { property: "og:image", content: "{image}" }
                meta { property: "og:image:width", content: "1280" }
                meta { property: "og:image:height", content: "640" }
                meta {
                    property: "og:image:alt",
                    content: "Run llama.cpp from Rust: cargo add lmcpp. Three lines of code start the server, ask it and stop it. Logos of Windows, macOS, Linux, NVIDIA, AMD and Intel.",
                }
                meta { name: "twitter:card", content: "summary_large_image" }
            }
        });
        let mut content = VirtualDom::new_with_props(Layout, LayoutProps { page });
        content.rebuild_in_place();
        let content = dioxus::ssr::render(&content);

        let html = template
            .replace(TITLE, &head)
            .replace(EMPTY, &format!(r#"<div id="written">{content}</div>"#));
        if page.reacts() {
            html
        } else {
            Self::without_program(&html)
        }
    }

    fn without_program(html: &str) -> String {
        const PARTS: [(&str, &str); 2] = [
            (r#"<link rel="preload" as="script""#, ">"),
            ("<script", "</script>"),
        ];
        let mut html = html.to_owned();
        for (start, end) in PARTS {
            let from = html.find(start).expect("`dx` should load the program");
            let length = html[from..].find(end).expect("the end of the tag") + end.len();
            html.replace_range(from..from + length, "");
        }
        assert!(
            !html.contains("<script") && !html.contains(r#"as="script""#),
            "a page without a program loads one"
        );
        html
    }

    /// The browser's program holds folder paths of this computer. They are blanked at the
    /// same length, because the file refers to its contents by position.
    fn blank_paths(&self) -> io::Result<()> {
        let home = env::home_dir().expect("a home folder");
        for file in fs::read_dir(self.folder.join("assets"))? {
            let path = file?.path();
            if path.extension().is_none_or(|kind| kind != "wasm") {
                continue;
            }
            let mut program = fs::read(&path)?;
            for private in [Path::new(Self::CRATE), &home] {
                let private = private.as_os_str().as_encoded_bytes();
                for start in 0..=program.len() - private.len() {
                    let bytes = &mut program[start..][..private.len()];
                    if bytes.eq_ignore_ascii_case(private) {
                        bytes.fill(b'.');
                    }
                }
            }
            fs::write(path, program)?;
        }
        Ok(())
    }

    /// Git with the folder as its files and a staging area beside it, so that the checkout
    /// stays as it is.
    fn git(&self, arguments: &[&str]) -> String {
        let output = Command::new("git")
            .args(["-c", "core.autocrlf=false", "--work-tree"])
            .arg(&self.folder)
            .args(arguments)
            .current_dir(Self::CRATE)
            .env(
                "GIT_INDEX_FILE",
                self.folder.with_file_name("gh-pages.index"),
            )
            .stderr(Stdio::inherit())
            .output()
            .expect("git should be installed");
        assert!(output.status.success(), "`git {}` failed", arguments[0]);
        String::from_utf8(output.stdout)
            .expect("git answers in UTF-8")
            .trim_end()
            .to_owned()
    }
}

/// What only the written files need.
impl Page {
    fn reacts(self) -> bool {
        matches!(self, Self::Compare | Self::Speed)
    }

    fn title(self) -> &'static str {
        match self {
            Self::Overview => "lmcpp: run llama.cpp from Rust",
            Self::Compare => "lmcpp compared",
            Self::LlamaServer => "lmcpp and llama-server",
            Self::Speed => "Speed of lmcpp and mistral.rs",
            Self::Alternatives => "When to pick something else",
            Self::Get => "Get lmcpp",
            Self::Missing => "Page not found",
        }
    }

    fn description(self) -> &'static str {
        match self {
            Self::Overview => {
                "Run a local GGUF model from Rust with automatic llama-server setup and backend selection."
            }
            Self::Compare => {
                "lmcpp, mistral.rs, Ollama and vLLM side by side. Tick what you need and see what still fits."
            }
            Self::LlamaServer => {
                "What lmcpp does when it runs llama-server for you, and what you give up."
            }
            Self::Speed => "Tokens per second of lmcpp and mistral.rs on Linux, macOS and Windows.",
            Self::Alternatives => {
                "When mistral.rs, llama-server, Ollama or vLLM fits better than lmcpp."
            }
            Self::Get => "How to add lmcpp to your Rust project.",
            Self::Missing => "There is no page at this address.",
        }
    }
}
