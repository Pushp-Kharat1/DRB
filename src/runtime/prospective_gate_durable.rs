//! Trusted experimental checkpoint protocol, single writer on local Linux.
//! Checkpointed state is not a write-ahead log; pre-checkpoint mutations are
//! not durable. Caller owns trusted storage and retains the latest receipt.
//! Never deserialize model trees; reconstruct owned models and compare exact
//! inference images before permitting a restored session to run.
use super::*;
use std::{
    fs::{self, File, OpenOptions},
    io::{self, BufReader, BufWriter, Write},
    path::{Path, PathBuf},
};

const FORMAT: u32 = 1;
const MAX_CHECKPOINT_BYTES: u64 = 256 * 1024 * 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct CheckpointId {
    pub owner: u64,
    pub generation: u64,
    pub attempts: u64,
    pub sequence: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DurableError {
    Io,
    TooLarge,
    Codec,
    Exists,
    CommitUncertain,
    Identity,
    State,
    ModelMismatch,
    Rebuild,
    Busy,
    Budget,
    Review,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FitIdentity {
    pub ids: Vec<EventId>,
    pub at: Tick,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ReviewDisposition {
    Reject,
    FurtherEvidenceRequired,
    ReviewedNoPublication,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LedgerEntry {
    pub sequence: u64,
    pub at: Tick,
    pub kind: LedgerKind,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum LedgerKind {
    Observe {
        id: EventId,
        role: Role,
        event: Tick,
        arrival: Tick,
        row_fingerprint: u64,
    },
    Label {
        id: EventId,
        value: f64,
        revision: u64,
        terminal: bool,
    },
    Correction {
        id: EventId,
    },
    Untracked,
    Refit {
        version: Version,
        fit: FitIdentity,
    },
    RefitFailed {
        fit: FitIdentity,
    },
    AttemptStart {
        id: u64,
        version: Version,
        fit: FitIdentity,
    },
    AttemptFailed {
        id: u64,
    },
    FitCompleted {
        id: u64,
        trees: usize,
    },
    Ready {
        id: u64,
    },
    Plan {
        id: u64,
        plan: Plan,
    },
    Cancel {
        id: u64,
    },
    Finish {
        assessment: Assessment,
    },
    Review {
        id: u64,
        incumbent: Version,
        reviewer: u64,
        disposition: ReviewDisposition,
    },
}

#[derive(Debug, PartialEq, Serialize, Deserialize)]
struct CandidateState {
    id: u64,
    version: Version,
    fit: FitIdentity,
    ready: Option<Tick>,
    plan: Option<Plan>,
    gate: Vec<EventId>,
    untracked: bool,
    trees: usize,
}

#[derive(Serialize)]
struct CheckpointRef<'a> {
    format: u32,
    receipt: CheckpointId,
    config: Config,
    now: Tick,
    highest_id: Option<EventId>,
    refits: u64,
    records: &'a BTreeMap<EventId, Record>,
    incumbent_fit: &'a Option<FitIdentity>,
    incumbent_image: Option<String>,
    candidate: Option<CandidateState>,
    candidate_image: Option<String>,
    ledger: &'a [LedgerEntry],
}

#[derive(Deserialize)]
struct CheckpointData {
    format: u32,
    receipt: CheckpointId,
    config: Config,
    now: Tick,
    highest_id: Option<EventId>,
    refits: u64,
    records: BTreeMap<EventId, Record>,
    incumbent_fit: Option<FitIdentity>,
    incumbent_image: Option<String>,
    candidate: Option<CandidateState>,
    candidate_image: Option<String>,
    ledger: Vec<LedgerEntry>,
}

struct LimitedWriter<W> {
    writer: W,
    written: u64,
    too_large: bool,
}
impl<W: Write> Write for LimitedWriter<W> {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        if self.written.saturating_add(bytes.len() as u64) > MAX_CHECKPOINT_BYTES {
            self.too_large = true;
            return Err(io::Error::other("checkpoint byte budget"));
        }
        let n = self.writer.write(bytes)?;
        self.written += n as u64;
        Ok(n)
    }
    fn flush(&mut self) -> io::Result<()> {
        self.writer.flush()
    }
}

fn filename(directory: &Path, id: CheckpointId) -> PathBuf {
    directory.join(format!("prospective-{}-{}.json", id.owner, id.sequence))
}

impl Session {
    /// Number of transitions bounds audit storage. Fit/refit count separately
    /// bounds larger fit-ID arrays; assessment evidence is bounded by the
    /// permanently disjoint row cap. No automatic recycling of evidence.
    fn ledger_limit(&self) -> usize {
        self.c.max_rows * 8 + self.c.attempts as usize * 64 + 16
    }
    pub(super) fn reserve_ledger(&self, count: usize) -> Result<(), Error> {
        // Preserve one terminal slot while a candidate exists. It can always
        // cancel/finish even when ordinary record admission runs out of space.
        let cleanup = usize::from(self.candidate.is_some());
        if self
            .ledger
            .len()
            .saturating_add(count)
            .saturating_add(cleanup)
            > self.ledger_limit()
        {
            Err(Error::Capacity)
        } else {
            Ok(())
        }
    }
    pub(super) fn reserve_terminal(&self) -> Result<(), Error> {
        if self.ledger.len() >= self.ledger_limit() {
            Err(Error::Capacity)
        } else {
            Ok(())
        }
    }
    pub(super) fn record(&mut self, at: Tick, kind: LedgerKind) {
        self.ledger.push(LedgerEntry {
            sequence: self.ledger.len() as u64 + 1,
            at,
            kind,
        });
    }
    pub fn checkpoint_id(&self) -> CheckpointId {
        CheckpointId {
            owner: self.version.owner,
            generation: self.version.generation,
            attempts: self.attempts,
            sequence: self.ledger.len() as u64,
        }
    }
    pub fn ledger(&self) -> &[LedgerEntry] {
        &self.ledger
    }
    pub fn ledger_capacity(&self) -> usize {
        self.ledger_limit()
    }

    /// Record review metadata only. There is no approval, promotion, rollback
    /// or publication operation, including for a favorable shadow result.
    /// A reviewer ID is externally authenticated; this is not a sign-off service.
    pub fn record_nonpublishing_review(
        &mut self,
        at: Tick,
        id: u64,
        incumbent: Version,
        reviewer: u64,
        disposition: ReviewDisposition,
    ) -> Result<(), DurableError> {
        if at < self.now || reviewer == 0 || incumbent.owner != self.version.owner {
            return Err(DurableError::Review);
        }
        if !self.ledger.iter().any(|e| matches!(&e.kind, LedgerKind::Finish { assessment } if assessment.candidate == id && assessment.incumbent == incumbent))
            || self.ledger.iter().any(|e| matches!(&e.kind, LedgerKind::Review { id: prior, .. } if *prior == id))
        {
            return Err(DurableError::Review);
        }
        self.reserve_ledger(1).map_err(|_| DurableError::Budget)?;
        self.now = at;
        self.record(
            at,
            LedgerKind::Review {
                id,
                incumbent,
                reviewer,
                disposition,
            },
        );
        Ok(())
    }

    /// Write an immutable checkpoint in a caller-owned trusted directory.
    /// File bytes are flushed and synced before the same-directory atomic
    /// no-overwrite hard link creates the visible receipt filename. Sync
    /// directory metadata afterward. A failure after link is CommitUncertain.
    /// Only the caller-held receipt selects a restart; no scan/latest guessing.
    pub fn checkpoint_trusted(&self, directory: &Path) -> Result<CheckpointId, DurableError> {
        if !cfg!(target_os = "linux") {
            return Err(DurableError::Io);
        }
        let receipt = self.checkpoint_id();
        let final_path = filename(directory, receipt);
        let temp_path = directory.join(format!(
            ".prospective-{}-{}-{}.pending",
            receipt.owner,
            receipt.sequence,
            std::process::id()
        ));
        let candidate = self.candidate.as_ref().map(|c| CandidateState {
            id: c.id,
            version: c.version,
            fit: FitIdentity {
                ids: c.fit.clone(),
                at: c.snapshot,
            },
            ready: c.ready,
            plan: c.plan,
            gate: c.gate.clone(),
            untracked: c.untracked,
            trees: c.model.trees(),
        });
        let data = CheckpointRef {
            format: FORMAT,
            receipt,
            config: self.c,
            now: self.now,
            highest_id: self.highest_id,
            refits: self.refits,
            records: &self.records,
            incumbent_fit: &self.incumbent_fit,
            incumbent_image: self
                .incumbent
                .as_ref()
                .map(Model::identity_json)
                .transpose()?,
            candidate,
            candidate_image: self
                .candidate
                .as_ref()
                .map(|c| c.model.identity_json())
                .transpose()?,
            ledger: &self.ledger,
        };
        let file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&temp_path)
            .map_err(|e| {
                if e.kind() == io::ErrorKind::AlreadyExists {
                    DurableError::Exists
                } else {
                    DurableError::Io
                }
            })?;
        let mut writer = LimitedWriter {
            writer: BufWriter::new(file),
            written: 0,
            too_large: false,
        };
        let encoded = serde_json::to_writer(&mut writer, &data);
        let prepared = if writer.too_large {
            Err(DurableError::TooLarge)
        } else if encoded.is_err() {
            Err(DurableError::Codec)
        } else {
            writer
                .flush()
                .and_then(|_| writer.writer.get_ref().sync_all())
                .map_err(|_| DurableError::Io)
        };
        drop(writer);
        if let Err(e) = prepared {
            let _ = fs::remove_file(&temp_path);
            return Err(e);
        }
        if let Err(e) = fs::hard_link(&temp_path, &final_path) {
            let _ = fs::remove_file(&temp_path);
            return Err(if e.kind() == io::ErrorKind::AlreadyExists {
                DurableError::Exists
            } else {
                DurableError::Io
            });
        }
        // A visible final name exists. Do not claim a clean failed write if
        // post-link cleanup or directory durability cannot be confirmed.
        fs::remove_file(&temp_path)
            .and_then(|_| File::open(directory)?.sync_all())
            .map_err(|_| DurableError::CommitUncertain)?;
        Ok(receipt)
    }

    /// Explicit trusted-owner restart. This loads no model trees from the
    /// checkpoint: recreate both owned models from the recorded Fit snapshots,
    /// compare exact inference images, and fail closed before returning state.
    /// Does not authenticate untrusted files or establish production recovery.
    pub fn restore_trusted(directory: &Path, expected: CheckpointId) -> Result<Self, DurableError> {
        if !cfg!(target_os = "linux") {
            return Err(DurableError::Io);
        }
        let file = File::open(filename(directory, expected)).map_err(|_| DurableError::Io)?;
        let meta = file.metadata().map_err(|_| DurableError::Io)?;
        if !meta.is_file() || meta.len() > MAX_CHECKPOINT_BYTES {
            return Err(DurableError::TooLarge);
        }
        let data: CheckpointData =
            serde_json::from_reader(BufReader::new(file)).map_err(|_| DurableError::Codec)?;
        if data.format != FORMAT || data.receipt != expected {
            return Err(DurableError::Identity);
        }
        let mut s = Session::new(expected.owner, data.config).map_err(|_| DurableError::State)?;
        if data.records.len() > s.c.max_rows
            || data.ledger.len() > s.ledger_limit()
            || expected.sequence != data.ledger.len() as u64
            || expected.attempts > s.c.attempts
            || data.refits > s.c.attempts + 1
        {
            return Err(DurableError::State);
        }
        audit_checkpoint(&data)?;
        s.version.generation = expected.generation;
        s.now = data.now;
        s.highest_id = data.highest_id;
        s.attempts = expected.attempts;
        s.refits = data.refits;
        s.records = data.records;
        s.ledger = data.ledger;
        s.incumbent_fit = data.incumbent_fit;
        if let (Some(fit), Some(image)) = (&s.incumbent_fit, data.incumbent_image) {
            s.incumbent = Some(s.restore_model(fit, &image)?);
        } else if s.incumbent_fit.is_some() {
            return Err(DurableError::State);
        }
        if let (Some(c), Some(image)) = (data.candidate, data.candidate_image) {
            let model = s.restore_model(&c.fit, &image)?;
            if model.trees() != c.trees {
                return Err(DurableError::ModelMismatch);
            }
            s.candidate = Some(Candidate {
                id: c.id,
                version: c.version,
                snapshot: c.fit.at,
                ready: c.ready,
                fit: c.fit.ids,
                model,
                plan: c.plan,
                gate: c.gate,
                untracked: c.untracked,
            });
        }
        Ok(s)
    }

    fn restore_model(&self, fit: &FitIdentity, image: &str) -> Result<Model, DurableError> {
        // A later correction invalidates future snapshots but must not rewrite
        // the original already-fitted incumbent. Terminal label values are
        // immutable in the ledger and the historical Fit snapshot is audited.
        let mut xs = Vec::with_capacity(fit.ids.len() * self.c.features);
        let mut ys = Vec::with_capacity(fit.ids.len());
        for id in &fit.ids {
            let r = self.records.get(id).ok_or(DurableError::State)?;
            if r.role != Role::Fit {
                return Err(DurableError::State);
            }
            let l = r
                .label
                .filter(|l| l.terminal && l.available <= fit.at)
                .ok_or(DurableError::State)?;
            xs.extend_from_slice(r.features.as_deref().ok_or(DurableError::State)?);
            ys.push(l.value);
        }
        let x = Array2::from_shape_vec((fit.ids.len(), self.c.features), xs)
            .map_err(|_| DurableError::State)?;
        let model = Model::fit(self.c, x.view(), &Array1::from_vec(ys))
            .map_err(|_| DurableError::Rebuild)?;
        if model.identity_json()? != image {
            return Err(DurableError::ModelMismatch);
        }
        Ok(model)
    }
}

#[derive(Default)]
struct AuditLabel {
    value: Option<Label>,
    corrected: bool,
}

fn valid_label(c: Config, value: f64) -> bool {
    value.is_finite()
        && (!matches!(c.objective, Objective::Binary) || value == 0. || value == 1.)
        && (!matches!(c.objective, Objective::Poisson) || value >= 0.)
}

fn label_equal(a: Option<Label>, b: Option<Label>) -> bool {
    match (a, b) {
        (None, None) => true,
        (Some(a), Some(b)) => {
            a.value.to_bits() == b.value.to_bits()
                && a.available == b.available
                && a.revision == b.revision
                && a.terminal == b.terminal
        }
        _ => false,
    }
}
fn row_fingerprint(x: &[f64]) -> u64 {
    x.iter()
        .flat_map(|v| v.to_bits().to_le_bytes())
        .fold(0xcbf29ce484222325u64, |h, b| {
            (h ^ u64::from(b)).wrapping_mul(0x100000001b3)
        })
}

/// Model-free replay of committed event/label/control ledger. Unlike model
/// reconstruction this does not need Gate features, and it checks original
/// terminal evidence at each finish, not labels that arrived later.
fn audit_checkpoint(d: &CheckpointData) -> Result<(), DurableError> {
    let mut clock = 0;
    let mut highest_id = None;
    let mut generation = 0u64;
    let mut attempts = 0u64;
    let mut refits = 0u64;
    let mut incumbent_fit: Option<FitIdentity> = None;
    let mut active: Option<CandidateState> = None;
    let mut fit_completed = false;
    let mut observed = BTreeMap::<EventId, AuditLabel>::new();
    let mut finished = BTreeMap::<u64, (Version, bool)>::new();
    let owner = d.receipt.owner;
    let cfg = d.config;

    let fit_valid = |fit: &FitIdentity, at: Tick, observed: &BTreeMap<EventId, AuditLabel>| {
        if fit.at != at
            || fit.ids.len() < cfg.min_fit
            || fit.ids.len() > cfg.max_fit
            || !fit.ids.windows(2).all(|w| w[0] < w[1])
        {
            return false;
        }
        let mut positives = 0;
        for id in &fit.ids {
            let Some(record) = d.records.get(id) else {
                return false;
            };
            let Some(state) = observed.get(id) else {
                return false;
            };
            let Some(label) = state.value.filter(|l| l.terminal && l.available <= at) else {
                return false;
            };
            if record.role != Role::Fit || state.corrected {
                return false;
            }
            positives += usize::from(label.value == 1.);
        }
        !matches!(cfg.objective, Objective::Binary)
            || (positives >= cfg.min_class && fit.ids.len() - positives >= cfg.min_class)
    };

    for (index, entry) in d.ledger.iter().enumerate() {
        let at = entry.at;
        if entry.sequence != index as u64 + 1 || at < clock || at > d.now {
            return Err(DurableError::State);
        }
        let version = Version { owner, generation };
        match &entry.kind {
            LedgerKind::Observe {
                id,
                role,
                event,
                arrival,
                row_fingerprint: fingerprint,
            } => {
                let r = d.records.get(id).ok_or(DurableError::State)?;
                if highest_id.is_some_and(|v| *id <= v)
                    || *event > *arrival
                    || *arrival > at
                    || *arrival < clock
                    || r.event != *event
                    || r.arrival != *arrival
                    || r.score != at
                    || r.role != *role
                    || r.row_fingerprint != *fingerprint
                {
                    return Err(DurableError::State);
                }
                match role {
                    Role::Fit => {
                        let x = r.features.as_deref().ok_or(DurableError::State)?;
                        if x.len() != cfg.features
                            || x.iter().any(|v| !v.is_finite())
                            || row_fingerprint(x) != *fingerprint
                            || r.pair.is_some()
                            || active
                                .as_ref()
                                .and_then(|c| c.plan)
                                .is_some_and(|p| *arrival >= p.start && *arrival < p.end)
                        {
                            return Err(DurableError::State);
                        }
                    }
                    Role::Gate(id_c) => {
                        let c = active.as_mut().ok_or(DurableError::State)?;
                        let ready = c.ready.ok_or(DurableError::State)?;
                        let plan = c.plan.ok_or(DurableError::State)?;
                        let (v, a, b) = r.pair.ok_or(DurableError::State)?;
                        if c.id != *id_c
                            || c.version != version
                            || v != version
                            || *event <= ready
                            || *arrival <= ready
                            || at <= ready
                            || *arrival < plan.start
                            || at >= plan.end
                            || c.gate.len() >= plan.expected
                            || r.features.is_some()
                            || !a.is_finite()
                            || !b.is_finite()
                        {
                            return Err(DurableError::State);
                        }
                        c.gate.push(*id);
                    }
                }
                highest_id = Some(*id);
                if observed.insert(*id, AuditLabel::default()).is_some() {
                    return Err(DurableError::State);
                }
            }
            LedgerKind::Label {
                id,
                value,
                revision,
                terminal,
            } => {
                let r = d.records.get(id).ok_or(DurableError::State)?;
                let state = observed.get_mut(id).ok_or(DurableError::State)?;
                if !valid_label(cfg, *value)
                    || at < r.score
                    || at - r.score >= cfg.pending_ttl
                    || *revision == 0
                    || state
                        .value
                        .is_some_and(|l| l.terminal || *revision <= l.revision)
                {
                    return Err(DurableError::State);
                }
                state.value = Some(Label {
                    value: *value,
                    available: at,
                    revision: *revision,
                    terminal: *terminal,
                });
            }
            LedgerKind::Correction { id } => {
                let state = observed.get_mut(id).ok_or(DurableError::State)?;
                if !state.value.is_some_and(|l| l.terminal) {
                    return Err(DurableError::State);
                }
                state.corrected = true;
            }
            LedgerKind::Untracked => {
                if let Some(c) = active.as_mut() {
                    if c.plan.is_some_and(|p| at >= p.start) {
                        c.untracked = true;
                    }
                }
            }
            LedgerKind::Refit { version: next, fit } => {
                if active.is_some()
                    || next.owner != owner
                    || next.generation != generation.checked_add(1).ok_or(DurableError::State)?
                    || !fit_valid(fit, at, &observed)
                    || refits >= cfg.attempts + 1
                {
                    return Err(DurableError::State);
                }
                generation = next.generation;
                refits += 1;
                incumbent_fit = Some(fit.clone());
            }
            LedgerKind::RefitFailed { fit } => {
                if active.is_some() || !fit_valid(fit, at, &observed) || refits >= cfg.attempts + 1
                {
                    return Err(DurableError::State);
                }
                refits += 1;
            }
            LedgerKind::AttemptStart {
                id,
                version: v,
                fit,
            } => {
                if generation == 0
                    || active.is_some()
                    || *v != version
                    || *id != attempts + 1
                    || attempts >= cfg.attempts
                    || !fit_valid(fit, at, &observed)
                {
                    return Err(DurableError::State);
                }
                attempts += 1;
                fit_completed = false;
                active = Some(CandidateState {
                    id: *id,
                    version: *v,
                    fit: fit.clone(),
                    ready: None,
                    plan: None,
                    gate: Vec::new(),
                    untracked: false,
                    trees: 0,
                });
            }
            LedgerKind::AttemptFailed { id } => {
                let c = active.as_ref().ok_or(DurableError::State)?;
                if c.id != *id || fit_completed || c.fit.at != at {
                    return Err(DurableError::State);
                }
                active = None;
            }
            LedgerKind::FitCompleted { id, trees } => {
                let c = active.as_mut().ok_or(DurableError::State)?;
                if c.id != *id || fit_completed || c.fit.at != at || *trees > cfg.trees {
                    return Err(DurableError::State);
                }
                c.trees = *trees;
                fit_completed = true;
            }
            LedgerKind::Ready { id } => {
                let c = active.as_mut().ok_or(DurableError::State)?;
                if c.id != *id || !fit_completed || c.ready.is_some() || at <= c.fit.at {
                    return Err(DurableError::State);
                }
                c.ready = Some(at);
            }
            LedgerKind::Plan { id, plan } => {
                let c = active.as_mut().ok_or(DurableError::State)?;
                let ready = c.ready.ok_or(DurableError::State)?;
                if c.id != *id
                    || c.plan.is_some()
                    || plan.start <= at
                    || plan.start <= ready
                    || plan.end <= plan.start
                    || plan.cutoff < plan.end
                    || plan.expected > cfg.max_gate
                    || plan.expected < cfg.min_gate
                {
                    return Err(DurableError::State);
                }
                c.plan = Some(*plan);
            }
            LedgerKind::Cancel { id } => {
                let c = active.as_ref().ok_or(DurableError::State)?;
                if c.id != *id || !fit_completed {
                    return Err(DurableError::State);
                }
                active = None;
            }
            LedgerKind::Finish { assessment } => {
                let c = active.as_ref().ok_or(DurableError::State)?;
                let plan = c.plan.ok_or(DurableError::State)?;
                if assessment.candidate != c.id
                    || assessment.incumbent != c.version
                    || assessment.fit_ids != c.fit.ids
                    || assessment.snapshot != c.fit.at
                    || Some(assessment.ready) != c.ready
                    || assessment.plan != plan
                    || assessment.evaluated_at != at
                    || at < plan.cutoff
                    || assessment.attempt_limit != cfg.attempts
                    || assessment.candidate_trees != c.trees
                    || assessment.evidence.len() != c.gate.len()
                {
                    return Err(DurableError::State);
                }
                let mut corrected = c.fit.ids.iter().any(|id| observed[id].corrected);
                let mut stale = false;
                let mut unknown = false;
                let mut positive = 0;
                let mut negative = 0;
                let mut a = 0.;
                let mut b = 0.;
                for (id, e) in c.gate.iter().zip(&assessment.evidence) {
                    let r = d.records.get(id).ok_or(DurableError::State)?;
                    let state = observed.get(id).ok_or(DurableError::State)?;
                    let (v, inc, cand) = r.pair.ok_or(DurableError::State)?;
                    let l = state
                        .value
                        .filter(|l| l.terminal && l.available <= plan.cutoff);
                    if e.event_id != *id
                        || e.row_fingerprint != r.row_fingerprint
                        || e.event_time != r.event
                        || e.arrival_time != r.arrival
                        || e.score_time != r.score
                        || e.incumbent != v
                        || e.candidate != c.id
                        || e.incumbent_prediction.to_bits() != inc.to_bits()
                        || e.candidate_prediction.to_bits() != cand.to_bits()
                        || e.label.map(f64::to_bits) != l.map(|l| l.value.to_bits())
                        || e.label_available != l.map(|l| l.available)
                    {
                        return Err(DurableError::State);
                    }
                    corrected |= state.corrected;
                    stale |= at - r.score > cfg.max_age;
                    if let Some(l) = l {
                        positive += usize::from(l.value == 1.);
                        negative += usize::from(l.value == 0.);
                        a += (inc - l.value).powi(2);
                        b += (cand - l.value).powi(2);
                    } else {
                        unknown = true;
                    }
                }
                let n = c.gate.len();
                let disposition = if c.untracked {
                    Disposition::Untracked
                } else if n != plan.expected {
                    Disposition::Missing
                } else if corrected {
                    Disposition::Corrected
                } else if unknown {
                    Disposition::Unknown
                } else if stale {
                    Disposition::Stale
                } else if matches!(cfg.objective, Objective::Binary)
                    && (positive < cfg.min_class || negative < cfg.min_class)
                {
                    Disposition::InsufficientSupport
                } else if !a.is_finite() || !b.is_finite() {
                    Disposition::InvalidLoss
                } else if b >= a {
                    Disposition::Rejected
                } else {
                    Disposition::ReviewRequired
                };
                let valid = matches!(
                    disposition,
                    Disposition::Rejected | Disposition::ReviewRequired
                );
                if assessment.disposition != disposition
                    || assessment.incumbent_loss.map(f64::to_bits)
                        != valid.then_some((a / n as f64).to_bits())
                    || assessment.candidate_loss.map(f64::to_bits)
                        != valid.then_some((b / n as f64).to_bits())
                    || finished.insert(c.id, (c.version, false)).is_some()
                {
                    return Err(DurableError::State);
                }
                active = None;
            }
            LedgerKind::Review {
                id,
                incumbent,
                reviewer,
                ..
            } => {
                let (v, reviewed) = finished.get_mut(id).ok_or(DurableError::Review)?;
                if *reviewer == 0 || *v != *incumbent || *reviewed {
                    return Err(DurableError::Review);
                }
                *reviewed = true;
            }
        }
        clock = at;
    }
    if clock != d.now
        || highest_id != d.highest_id
        || generation != d.receipt.generation
        || attempts != d.receipt.attempts
        || refits != d.refits
        || incumbent_fit != d.incumbent_fit
        || incumbent_fit.is_some() != d.incumbent_image.is_some()
        || active != d.candidate
        || active.is_some() != d.candidate_image.is_some()
        || active.is_some() && !fit_completed
        || observed.len() != d.records.len()
    {
        return Err(DurableError::State);
    }
    for (id, r) in &d.records {
        let state = observed.get(id).ok_or(DurableError::State)?;
        if !label_equal(state.value, r.label) || state.corrected != r.corrected {
            return Err(DurableError::State);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;
    use std::sync::atomic::{AtomicU64, Ordering};
    static DIR_ID: AtomicU64 = AtomicU64::new(0);

    struct FixtureDirectory(PathBuf);
    impl FixtureDirectory {
        fn new() -> Self {
            let id = DIR_ID.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "drb-prospective-83-{}-{}",
                std::process::id(),
                id
            ));
            fs::create_dir(&path).unwrap();
            Self(path)
        }
    }
    impl Drop for FixtureDirectory {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn config(objective: Objective) -> Config {
        Config {
            features: 1,
            max_rows: 48,
            max_fit: 8,
            max_gate: 4,
            min_fit: 4,
            min_gate: 2,
            min_class: 1,
            attempts: 3,
            max_age: 40,
            pending_ttl: 40,
            trees: 3,
            depth: 2,
            seed: 123,
            objective,
        }
    }
    fn target(o: Objective, x: f64) -> f64 {
        if matches!(o, Objective::Binary) {
            if x > 0. {
                1.
            } else {
                0.
            }
        } else {
            2. + x
        }
    }
    fn fixture(o: Objective) -> (Session, Vec<EventId>, Vec<EventId>) {
        let mut s = Session::new(831, config(o)).unwrap();
        // Two distinct chronological Fit cohorts; terminal labels arrive out of event order.
        let a: Vec<_> = (1..=8).collect();
        for (i, id) in a.iter().enumerate() {
            let x = if i % 2 == 0 { -1. } else { 1. };
            s.observe(*id, 1, 1 + i as u64, 1 + i as u64, Role::Fit, &[x])
                .unwrap();
        }
        for (i, id) in a.iter().enumerate().rev() {
            let x = if i % 2 == 0 { -1. } else { 1. };
            s.label(*id, 9 + (7 - i) as u64, target(o, x), 1, true)
                .unwrap();
        }
        s.refit(17, &a).unwrap();
        let b: Vec<_> = (9..=16).collect();
        for (i, id) in b.iter().enumerate() {
            let x = if i % 2 == 0 { -1. } else { 1. };
            s.observe(*id, 18, 18 + i as u64, 18 + i as u64, Role::Fit, &[x])
                .unwrap();
        }
        for (i, id) in b.iter().enumerate().rev() {
            let x = if i % 2 == 0 { -1. } else { 1. };
            s.label(*id, 26 + (7 - i) as u64, target(o, -x), 1, true)
                .unwrap();
        }
        (s, a, b)
    }
    fn open(s: &mut Session, b: &[EventId]) -> u64 {
        let id = s.train_candidate(34, b).unwrap();
        s.ready(35, id).unwrap();
        s.plan(
            35,
            id,
            Plan {
                start: 36,
                end: 40,
                cutoff: 44,
                expected: 2,
            },
        )
        .unwrap();
        id
    }
    fn complete(s: &mut Session, id: u64, o: Objective) -> Assessment {
        s.observe(18, 37, 37, 37, Role::Gate(id), &[1.]).unwrap();
        s.label(18, 38, target(o, 1.), 1, true).unwrap();
        s.label(17, 40, target(o, -1.), 2, true).unwrap();
        s.finish(44, id).unwrap()
    }
    fn prediction_bits(s: &Session) -> Vec<u64> {
        s.predict(array![[-1.], [1.], [0.]].view())
            .unwrap()
            .iter()
            .map(|v| v.to_bits())
            .collect()
    }

    #[test]
    fn phase83_durable_midgate_restart_exact_all_objectives() {
        for o in [
            Objective::Binary,
            Objective::Mse,
            Objective::Huber(1.),
            Objective::Poisson,
        ] {
            let dir = FixtureDirectory::new();
            let (mut live, _, b) = fixture(o);
            let id = open(&mut live, &b);
            live.observe(17, 36, 36, 36, Role::Gate(id), &[-1.])
                .unwrap();
            live.label(17, 36, target(o, 1.), 1, false).unwrap();
            let pre = prediction_bits(&live);
            let receipt = live.checkpoint_trusted(&dir.0).unwrap();
            let mut resumed = Session::restore_trusted(&dir.0, receipt).unwrap();
            assert_eq!(prediction_bits(&resumed), pre);
            assert_eq!(resumed.checkpoint_id(), receipt);
            assert_eq!(resumed.ledger(), live.ledger());
            assert_eq!(resumed.feature_values(), 16);
            assert_eq!(resumed.records.get(&17).unwrap().features, None);
            let a = complete(&mut live, id, o);
            let b = complete(&mut resumed, id, o);
            assert_eq!(a, b);
            assert_eq!(resumed.ledger(), live.ledger());
            assert_eq!(prediction_bits(&resumed), pre);
            assert_eq!(resumed.version(), a.incumbent);
            assert_eq!(resumed.attempts(), 1);
            // Immutable historical assessment; a later correction cannot change its model/labels.
            resumed.invalidate_terminal(1, 45).unwrap();
            resumed
                .record_nonpublishing_review(
                    46,
                    id,
                    a.incumbent,
                    123,
                    ReviewDisposition::ReviewedNoPublication,
                )
                .unwrap();
            assert_eq!(
                resumed.record_nonpublishing_review(
                    46,
                    id,
                    a.incumbent,
                    123,
                    ReviewDisposition::Reject
                ),
                Err(DurableError::Review)
            );
            let receipt2 = resumed.checkpoint_trusted(&dir.0).unwrap();
            let again = Session::restore_trusted(&dir.0, receipt2).unwrap();
            assert_eq!(prediction_bits(&again), pre);
            assert_eq!(again.ledger(), resumed.ledger());
            assert!(again.records.get(&1).unwrap().corrected);
            assert_eq!(again.version(), a.incumbent);
        }
    }

    #[test]
    fn phase83_durable_atomic_receipt_and_uncommitted_temp() {
        let dir = FixtureDirectory::new();
        let (mut s, a, b) = fixture(Objective::Mse);
        let id1 = s.checkpoint_trusted(&dir.0).unwrap();
        let before = fs::read(filename(&dir.0, id1)).unwrap();
        assert_eq!(s.checkpoint_trusted(&dir.0), Err(DurableError::Exists));
        assert_eq!(fs::read(filename(&dir.0, id1)).unwrap(), before);
        // An ordinary interrupted producer has not linked its final receipt.
        // Such a pending filename must not be discovered as the latest snapshot.
        let pending = dir.0.join(".prospective-831-next.pending");
        fs::write(&pending, b"ordinary uncommitted checkpoint").unwrap();
        let id = open(&mut s, &b);
        s.cancel(36, id).unwrap();
        s.refit(37, &a).unwrap();
        let id2 = s.checkpoint_trusted(&dir.0).unwrap();
        assert!(id2.sequence > id1.sequence);
        assert!(id2.generation > id1.generation);
        let stale_identity = CheckpointId {
            sequence: id1.sequence,
            ..id2
        };
        assert!(matches!(
            Session::restore_trusted(&dir.0, stale_identity),
            Err(DurableError::Identity)
        ));
        let restored = Session::restore_trusted(&dir.0, id2).unwrap();
        assert_eq!(restored.attempts(), 1);
        assert_eq!(restored.version().generation, 2);
        assert_eq!(restored.ledger(), s.ledger());
        assert_eq!(prediction_bits(&restored), prediction_bits(&s));
        assert_eq!(fs::read(filename(&dir.0, id1)).unwrap(), before);
        assert!(pending.exists());
    }

    #[test]
    fn phase83_durable_late_label_does_not_rewrite_finished_evidence() {
        let dir = FixtureDirectory::new();
        let (mut s, _, b) = fixture(Objective::Binary);
        let id = open(&mut s, &b);
        s.observe(17, 36, 36, 36, Role::Gate(id), &[-1.]).unwrap();
        s.observe(18, 37, 37, 37, Role::Gate(id), &[1.]).unwrap();
        s.label(17, 38, 0., 1, true).unwrap();
        s.label(18, 39, 0., 1, false).unwrap();
        let initial = s.finish(44, id).unwrap();
        assert_eq!(initial.disposition, Disposition::Unknown);
        s.label(18, 45, 1., 2, true).unwrap();
        let receipt = s.checkpoint_trusted(&dir.0).unwrap();
        let mut restored = Session::restore_trusted(&dir.0, receipt).unwrap();
        let stored = restored
            .ledger()
            .iter()
            .find_map(|e| match &e.kind {
                LedgerKind::Finish { assessment } => Some(assessment),
                _ => None,
            })
            .unwrap();
        assert_eq!(stored, &initial);
        assert!(stored.evidence[1].label.is_none());
        assert_eq!(restored.records.get(&18).unwrap().label.unwrap().value, 1.);
        assert_eq!(
            restored.train_candidate(46, &[1, 2, 17, 18]),
            Err(Error::Role)
        );
        assert_eq!(restored.attempts(), 1);
        let next = restored.train_candidate(46, &b).unwrap();
        assert_eq!(next, 2);
        restored.cancel(47, next).unwrap();
        assert_eq!(restored.attempts(), 2);
    }

    #[test]
    fn phase83_durable_capacity_reserves_terminal_and_refit_budget() {
        let dir = FixtureDirectory::new();
        let (mut s, a, b) = fixture(Objective::Mse);
        let id = s.train_candidate(34, &b).unwrap();
        // Ordinary repeated missing-source notices exhaust the bounded ledger
        // without changing the incumbent or consuming additional attempts.
        while s.untracked(35).is_ok() {}
        assert_eq!(s.ledger().len() + 1, s.ledger_capacity());
        let before = prediction_bits(&s);
        s.cancel(35, id).unwrap();
        assert_eq!(s.ledger().len(), s.ledger_capacity());
        assert_eq!(prediction_bits(&s), before);
        assert_eq!(s.refit(36, &a), Err(Error::Capacity));
        let receipt = s.checkpoint_trusted(&dir.0).unwrap();
        let restored = Session::restore_trusted(&dir.0, receipt).unwrap();
        assert_eq!(restored.ledger(), s.ledger());
        assert_eq!(restored.attempts(), 1);
        let (mut s, a, _) = fixture(Objective::Mse);
        for t in 34..=36 {
            s.refit(t, &a).unwrap();
        }
        assert_eq!(s.refit(37, &a), Err(Error::Budget));
    }

    #[test]
    fn phase83_durable_postcutoff_untracked_notice_remains_in_ledger() {
        let dir = FixtureDirectory::new();
        let (mut s, _, b) = fixture(Objective::Binary);
        let id = open(&mut s, &b);
        s.observe(17, 36, 36, 36, Role::Gate(id), &[-1.]).unwrap();
        s.observe(18, 37, 37, 37, Role::Gate(id), &[1.]).unwrap();
        s.label(17, 38, 1., 1, true).unwrap();
        s.label(18, 39, 0., 1, true).unwrap();
        s.untracked(45).unwrap();
        let a = s.finish(45, id).unwrap();
        assert_eq!(a.disposition, Disposition::Untracked);
        assert!(a.incumbent_loss.is_none());
        let receipt = s.checkpoint_trusted(&dir.0).unwrap();
        let restored = Session::restore_trusted(&dir.0, receipt).unwrap();
        assert_eq!(restored.ledger(), s.ledger());
        assert_eq!(prediction_bits(&restored), prediction_bits(&s));
    }

    #[test]
    fn phase83_durable_writer_budget_and_pre_ready_restart() {
        let mut writer = LimitedWriter {
            writer: Vec::<u8>::new(),
            written: MAX_CHECKPOINT_BYTES - 1,
            too_large: false,
        };
        assert!(writer.write_all(&[1, 2]).is_err());
        assert!(writer.too_large);
        assert!(writer.writer.is_empty());
        let dir = FixtureDirectory::new();
        let (mut s, _, b) = fixture(Objective::Mse);
        let id = s.train_candidate(34, &b).unwrap();
        let receipt = s.checkpoint_trusted(&dir.0).unwrap();
        let mut restored = Session::restore_trusted(&dir.0, receipt).unwrap();
        assert_eq!(
            restored.plan(
                35,
                id,
                Plan {
                    start: 36,
                    end: 40,
                    cutoff: 44,
                    expected: 2
                }
            ),
            Err(Error::NotReady)
        );
        assert_eq!(restored.ready(34, id), Err(Error::NotReady));
        restored.ready(35, id).unwrap();
        restored.cancel(36, id).unwrap();
        assert_eq!(restored.attempts(), 1);
        assert_eq!(prediction_bits(&restored), prediction_bits(&s));
    }
}
