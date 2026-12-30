//! lmcpp multipart requests
//! ========================
//!
//! [`Form`] encodes text fields and a single file for endpoints such as transcription.

/// A `multipart/form-data` body and its matching boundary.
pub struct Form {
    boundary: String,
    body: Vec<u8>,
}

impl Form {
    /// Use the endpoint's fixed field names with lowercase ASCII letters and
    /// underscores. Field values are text and the file can contain arbitrary bytes.
    pub fn new(fields: &[(&'static str, &str)], file: (&'static str, &[u8])) -> Self {
        // Random and chosen after the content, so the content can't end its part early.
        let boundary = uuid::Uuid::new_v4().simple().to_string();
        let mut form = Self {
            boundary,
            body: Vec::new(),
        };
        for (name, value) in fields {
            form.part(name, "", value.as_bytes());
        }
        // The server takes a part for a file only if it has a file name.
        let (name, content) = file;
        form.part(name, "; filename=\"file\"", content);
        form.body
            .extend_from_slice(format!("--{}--\r\n", form.boundary).as_bytes());
        form
    }

    pub fn content_type(&self) -> String {
        format!("multipart/form-data; boundary={}", self.boundary)
    }

    pub fn body(&self) -> &[u8] {
        &self.body
    }

    fn part(&mut self, name: &'static str, attributes: &str, content: &[u8]) {
        debug_assert!(
            name.bytes().all(|b| b.is_ascii_lowercase() || b == b'_'),
            "a field name must not need escaping: {name}"
        );
        debug_assert!(
            !content
                .windows(self.boundary.len())
                .any(|bytes| bytes == self.boundary.as_bytes()),
            "the boundary must not occur in the content"
        );
        let head = format!(
            "--{}\r\nContent-Disposition: form-data; name=\"{name}\"{attributes}\r\n\r\n",
            self.boundary
        );
        self.body.reserve(head.len() + content.len() + 2);
        self.body.extend_from_slice(head.as_bytes());
        self.body.extend_from_slice(content);
        self.body.extend_from_slice(b"\r\n");
    }
}
