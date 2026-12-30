//! lmcpp - Per-model request reports
//! =================================
//!
//! [`RequestLog::report`] snapshots a live log. [`RequestReport::read`]
//! summarizes committed calls without starting a writer.

use std::{collections::BTreeMap, fmt, io, num::NonZero, path::Path};

use super::*;

/// A snapshot of recorded calls, grouped by model, hardware, backend, context and versions.
#[derive(Debug, Clone, Serialize)]
pub struct RequestReport {
    schema: &'static str,
    request_count: u64,
    models: Vec<ModelStats>,
}

impl RequestLog {
    /// Include pending writes from this log and its clones. Finish streams first.
    /// Only recorded calls are counted. Check [`Self::dropped`] for losses.
    pub fn report(&self) -> io::Result<RequestReport> {
        let mut groups = Groups::default();
        let count = self.for_each(|call| groups.observe(call))?;
        Ok(groups.finish(count))
    }
}

impl RequestReport {
    /// Read committed data without opening a writer. A missing log returns
    /// [`io::ErrorKind::NotFound`]. Use [`RequestLog::report`] to include earlier
    /// writes queued on a live handle and its clones.
    pub fn read(path: impl AsRef<Path>) -> io::Result<Self> {
        let mut groups = Groups::default();
        let count = RequestLog::visit_existing(path.as_ref(), |call| groups.observe(call))?;
        Ok(groups.finish(count))
    }

    /// Total recorded calls across all groups, including failures and abandoned streams.
    pub fn request_count(&self) -> u64 {
        self.request_count
    }

    /// One entry per model, size, hardware label or log ID, backend, context and versions.
    /// If a model ID is missing, the key uses the label or, failing that, the session.
    pub fn models(&self) -> &[ModelStats] {
        &self.models
    }
}

impl fmt::Display for RequestReport {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.models.is_empty() {
            return f.write_str("No recorded requests.");
        }
        write!(f, "Requests    {}", self.request_count)?;
        for model in &self.models {
            write!(f, "\n\n{model}")?;
        }
        Ok(())
    }
}

/// All recorded calls contribute to outcomes. Rates, latency and cache statistics
/// require a completed call with separate timing for every answer, at least two
/// generated tokens per answer and positive decode time. Each answer's first
/// token comes from prompt processing and is excluded from decode rates.
/// Missing measurements serialize as JSON null.
#[derive(Debug, Clone, Serialize)]
#[non_exhaustive]
pub struct ModelStats {
    /// First nonblank label, falling back to the model ID or session.
    pub name: String,
    pub model_id: Option<String>,
    pub model_bytes: Option<u64>,
    pub hardware_label: Option<String>,
    pub log_id: Option<String>,
    pub backend: String,
    pub context_tokens: Option<u64>,
    pub lmcpp_version: String,
    pub llama_cpp_tag: Option<String>,
    pub request_count: u64,
    pub completed: u64,
    pub failed: u64,
    pub timed_out: u64,
    pub abandoned: u64,
    pub incomplete: u64,
    pub measured_count: u64,
    /// Arithmetic mean of the individual request rates.
    pub mean_tps: Option<f64>,
    /// Decode steps divided by summed server decode seconds across answers.
    pub pooled_tps: Option<f64>,
    pub median_latency_ms: Option<f64>,
    /// Nearest-rank 95th percentile of client elapsed times.
    pub p95_latency_ms: Option<f64>,
    /// Measured streams that delivered nonempty text.
    pub first_text_count: u64,
    pub median_first_text_ms: Option<f64>,
    /// Percentage of prompt tokens reused across answers reporting both counts.
    pub cache_percent: Option<f64>,
}

impl fmt::Display for ModelStats {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Model       {:?}", self.name)?;
        if let Some(id) = &self.model_id
            && id != &self.name
        {
            write!(f, "  ({id})")?;
        }
        writeln!(f)?;
        if let Some(label) = &self.hardware_label {
            writeln!(f, "Hardware    {label:?}")?;
        } else if let Some(id) = &self.log_id {
            writeln!(f, "Log ID      {id}")?;
        }
        write!(
            f,
            "Runtime     {} · lmcpp {} · llama.cpp {}",
            self.backend,
            self.lmcpp_version,
            self.llama_cpp_tag.as_deref().unwrap_or("custom")
        )?;
        if let Some(ctx) = self.context_tokens {
            write!(f, " · {ctx} context tokens")?;
        }
        if let Some(bytes) = self.model_bytes {
            write!(f, " · {bytes} bytes")?;
        }
        writeln!(
            f,
            "\nCalls       {} total, {} completed, {} failed, {} timed out, {} abandoned, {} incomplete",
            self.request_count,
            self.completed,
            self.failed,
            self.timed_out,
            self.abandoned,
            self.incomplete
        )?;
        write!(f, "Decode      {} measured", self.measured_count)?;
        if let (Some(mean), Some(pooled)) = (self.mean_tps, self.pooled_tps) {
            write!(f, " · {mean:.2} tok/s mean · {pooled:.2} tok/s pooled")?;
        }
        if let (Some(median), Some(p95)) = (self.median_latency_ms, self.p95_latency_ms) {
            write!(f, "\nLatency     {median:.3} ms median · {p95:.3} ms p95")?;
        }
        if let Some(first) = self.median_first_text_ms {
            write!(
                f,
                "\nFirst text  {first:.3} ms median · {} streams",
                self.first_text_count
            )?;
        }
        if let Some(percent) = self.cache_percent {
            write!(f, "\nCached      {percent:.2}% of reported prompt tokens")?;
        }
        Ok(())
    }
}

#[derive(PartialEq, Eq, PartialOrd, Ord)]
enum ModelKey {
    Id(String),
    Label(String),
    Session(String),
}

#[derive(PartialEq, Eq, PartialOrd, Ord)]
struct Group {
    model: ModelKey,
    model_bytes: Option<u64>,
    hardware_label: Option<String>,
    log_id: Option<String>,
    backend: String,
    context_tokens: Option<u64>,
    lmcpp_version: String,
    llama_cpp_tag: Option<String>,
}

#[derive(Default)]
struct Groups(BTreeMap<Group, Totals>);

impl Groups {
    fn observe(&mut self, call: RequestMetrics) -> io::Result<()> {
        let label = call.model_label.filter(|s| !s.trim().is_empty());
        let model = match (call.model_id, &label) {
            (Some(id), _) => ModelKey::Id(id),
            (None, Some(name)) => ModelKey::Label(name.clone()),
            (None, None) => ModelKey::Session(call.session_id),
        };
        let group = Group {
            model,
            model_bytes: call.model_bytes,
            hardware_label: call.hardware_label,
            log_id: call.log_id,
            backend: call.backend,
            context_tokens: call.context_tokens,
            lmcpp_version: call.lmcpp_version,
            llama_cpp_tag: call.llama_cpp_tag,
        };
        let totals = self.0.entry(group).or_default();
        if totals.label.is_none() {
            totals.label = label;
        }
        let [completed, failed, timed_out, abandoned, incomplete] = &mut totals.outcomes;
        let count = match call.outcome {
            RequestOutcome::Completed => completed,
            RequestOutcome::Failed => failed,
            RequestOutcome::TimedOut => timed_out,
            RequestOutcome::Abandoned => abandoned,
            RequestOutcome::Incomplete => incomplete,
        };
        *count += 1;
        if call.outcome == RequestOutcome::Completed {
            let first = if call.streaming {
                call.first_text_us
            } else {
                None
            };
            totals.measure(&call.answers, call.elapsed_us, first);
        }
        Ok(())
    }

    fn finish(self, request_count: u64) -> RequestReport {
        let models: Vec<_> = self
            .0
            .into_iter()
            .map(|(group, totals)| totals.finish(group))
            .collect();
        debug_assert_eq!(
            models.iter().map(|m| m.request_count).sum::<u64>(),
            request_count,
            "every logged request must contribute to exactly one group"
        );
        RequestReport {
            schema: "lmcpp.report.v1",
            request_count,
            models,
        }
    }
}

#[derive(Default)]
struct Totals {
    label: Option<String>,
    outcomes: [u64; 5],
    rate_sum: f64,
    steps: u128,
    decode_us: u128,
    cached: u128,
    prompt: u128,
    latency_us: Vec<u64>,
    first_text_us: Vec<u64>,
}

impl Totals {
    fn measure(&mut self, answers: &[AnswerMetrics], elapsed_us: u64, first: Option<u64>) {
        if answers.is_empty() {
            return;
        }
        let (mut steps, mut us) = (0u128, 0u128);
        for answer in answers {
            let (Some(_), Some(n), Some(time)) =
                (answer.index, answer.generated_tokens, answer.generation_us)
            else {
                return;
            };
            if n < 2 || time == 0 {
                return;
            }
            // llama.cpp produces the first token of each answer during prompt evaluation.
            steps += u128::from(n - 1);
            us += u128::from(time);
        }
        self.rate_sum += steps as f64 * 1e6 / us as f64;
        self.steps += steps;
        self.decode_us += us;
        self.latency_us.push(elapsed_us);
        self.first_text_us.extend(first);
        for answer in answers {
            if let (Some(cached), Some(prompt)) = (answer.cached_tokens, answer.prompt_tokens)
                && cached <= prompt
            {
                self.cached += u128::from(cached);
                self.prompt += u128::from(prompt);
            }
        }
    }

    fn median_ms(sorted: &[u64]) -> Option<f64> {
        let n = sorted.len();
        (n > 0).then(|| (sorted[(n - 1) / 2] as f64 + sorted[n / 2] as f64) / 2000.)
    }

    fn finish(mut self, group: Group) -> ModelStats {
        let (name, model_id) = match group.model {
            ModelKey::Id(id) => (self.label.unwrap_or_else(|| id.clone()), Some(id)),
            ModelKey::Label(name) => (name, None),
            ModelKey::Session(id) => (format!("Session {id}"), None),
        };
        let [completed, failed, timed_out, abandoned, incomplete] = self.outcomes;
        self.latency_us.sort_unstable();
        self.first_text_us.sort_unstable();
        let n = self.latency_us.len();
        ModelStats {
            name,
            model_id,
            model_bytes: group.model_bytes,
            hardware_label: group.hardware_label,
            log_id: group.log_id,
            backend: group.backend,
            context_tokens: group.context_tokens,
            lmcpp_version: group.lmcpp_version,
            llama_cpp_tag: group.llama_cpp_tag,
            request_count: self.outcomes.iter().sum(),
            completed,
            failed,
            timed_out,
            abandoned,
            incomplete,
            measured_count: n as u64,
            mean_tps: NonZero::new(n).map(|count| self.rate_sum / count.get() as f64),
            pooled_tps: NonZero::new(self.decode_us)
                .map(|us| self.steps as f64 * 1e6 / us.get() as f64),
            median_latency_ms: Self::median_ms(&self.latency_us),
            // ceil(0.95 * n) = n - floor(n / 20).
            p95_latency_ms: (n > 0).then(|| self.latency_us[n - n / 20 - 1] as f64 / 1000.),
            first_text_count: self.first_text_us.len() as u64,
            median_first_text_ms: Self::median_ms(&self.first_text_us),
            cache_percent: NonZero::new(self.prompt)
                .map(|prompt| self.cached as f64 * 100. / prompt.get() as f64),
        }
    }
}
