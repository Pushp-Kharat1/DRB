//! Experimental, sequential prospective evaluation. Never publishes a candidate.
//! One finite evidence family; no automatic activation or statistical claims.
//! Trusted explicit checkpoints permit experimental restart, not publication.
//! Caller must supply authoritative event time, observed-arrival time, and terminal
//! label revisions; source completeness and independent sampling require review.
#[path = "prospective_gate_durable.rs"]
mod durable;
use crate::{
    huber_loss::HuberLoss,
    model::OptimizedPKBoostShannon,
    regression::{PKBoostRegressor, RegressionLossType},
};
#[cfg(not(feature = "restricted"))]
pub use durable::{CheckpointId, ReviewDisposition};
pub use durable::{DurableError, FitIdentity, LedgerEntry, LedgerKind};
use ndarray::{Array1, Array2, ArrayView2};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

pub type Tick = u64;
pub type EventId = u64;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Version {
    pub owner: u64,
    pub generation: u64,
}
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum Objective {
    Binary,
    Mse,
    Huber(f64),
    Poisson,
}
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Config {
    pub features: usize,
    pub max_rows: usize,
    pub max_fit: usize,
    pub max_gate: usize,
    pub min_fit: usize,
    pub min_gate: usize,
    pub min_class: usize,
    pub attempts: u64,
    pub max_age: Tick,
    pub pending_ttl: Tick,
    pub trees: usize,
    pub depth: usize,
    pub seed: u64,
    pub objective: Objective,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Error {
    Config,
    Clock,
    Identity,
    Shape,
    Domain,
    Capacity,
    Role,
    Label,
    NotReady,
    Busy,
    NoIncumbent,
    NoCandidate,
    Budget,
    Fit,
    Score,
    Plan,
    NotMature,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Role {
    Fit,
    Gate(u64),
}
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Plan {
    pub start: Tick,
    pub end: Tick,
    pub cutoff: Tick,
    pub expected: usize,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Disposition {
    Missing,
    Unknown,
    Corrected,
    Stale,
    InsufficientSupport,
    Untracked,
    InvalidLoss,
    Rejected,
    ReviewRequired,
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Evidence {
    pub event_id: EventId,
    pub row_fingerprint: u64,
    pub event_time: Tick,
    pub arrival_time: Tick,
    pub score_time: Tick,
    pub incumbent: Version,
    pub candidate: u64,
    pub incumbent_prediction: f64,
    pub candidate_prediction: f64,
    pub label: Option<f64>,
    pub label_available: Option<Tick>,
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Assessment {
    pub candidate: u64,
    pub incumbent: Version,
    pub disposition: Disposition,
    pub fit_ids: Vec<EventId>,
    pub snapshot: Tick,
    pub ready: Tick,
    pub plan: Plan,
    pub evaluated_at: Tick,
    pub evidence: Vec<Evidence>,
    pub incumbent_loss: Option<f64>,
    pub candidate_loss: Option<f64>,
    pub attempt_limit: u64,
    pub candidate_trees: usize,
}
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
struct Label {
    value: f64,
    available: Tick,
    revision: u64,
    terminal: bool,
}
#[derive(Debug, PartialEq, Serialize, Deserialize)]
struct Record {
    role: Role,
    row_fingerprint: u64,
    event: Tick,
    arrival: Tick,
    score: Tick,
    features: Option<Vec<f64>>,
    pair: Option<(Version, f64, f64)>,
    label: Option<Label>,
    corrected: bool,
}
enum Model {
    Binary(OptimizedPKBoostShannon),
    Regression(PKBoostRegressor),
}
impl Model {
    fn fit(c: Config, x: ArrayView2<'_, f64>, y: &Array1<f64>) -> Result<Self, Error> {
        match c.objective {
            Objective::Binary => {
                let mut m = OptimizedPKBoostShannon::builder()
                    .n_estimators(c.trees)
                    .max_depth(c.depth)
                    .min_samples_split(2)
                    .min_child_weight(0.01)
                    .subsample(1.)
                    .colsample_bytree(1.)
                    .histogram_bins(32)
                    .random_seed(c.seed)
                    .build();
                m.fit(x, y.view(), None, false).map_err(|_| Error::Fit)?;
                // Drop rebuilding-only binned training cache; gate predictions use the fitted model.
                m.binned_data_cache = None;
                Ok(Self::Binary(m))
            }
            o => {
                let mut m = PKBoostRegressor::new();
                m.n_estimators = c.trees;
                m.max_depth = c.depth;
                m.random_seed = c.seed;
                m.min_samples_split = 2;
                m.min_child_weight = 0.01;
                m.subsample = 1.;
                m.colsample_bytree = 1.;
                match o {
                    Objective::Mse => {}
                    Objective::Huber(delta) => {
                        m.loss_type = RegressionLossType::Huber { delta };
                        m.huber_loss = Some(HuberLoss::new(delta));
                    }
                    Objective::Poisson => m.loss_type = RegressionLossType::Poisson,
                    _ => unreachable!(),
                }
                m.fit(x, y.view(), None, false).map_err(|_| Error::Fit)?;
                Ok(Self::Regression(m))
            }
        }
    }
    fn identity_json(&self) -> Result<String, DurableError> {
        match self {
            Self::Binary(m) => serde_json::to_string(m),
            Self::Regression(m) => m.prospective_identity_json(),
        }
        .map_err(|_| DurableError::Codec)
    }
    fn trees(&self) -> usize {
        match self {
            Self::Binary(m) => m.trees.len(),
            Self::Regression(m) => m.trees.len(),
        }
    }
    fn predict(&self, x: ArrayView2<'_, f64>) -> Result<Array1<f64>, Error> {
        match self {
            Self::Binary(m) => m.predict_proba(x),
            Self::Regression(m) => m.predict(x),
        }
        .map_err(|_| Error::Score)
    }
}
struct Candidate {
    id: u64,
    version: Version,
    snapshot: Tick,
    ready: Option<Tick>,
    fit: Vec<EventId>,
    model: Model,
    plan: Option<Plan>,
    gate: Vec<EventId>,
    untracked: bool,
}

/// Native owner of an incumbent and at most one candidate. Candidate construction,
/// inference and evidence scoring cannot be supplied externally or mix model identities.
/// Rows are never evicted: a finite family stops at capacity, preserving identity
/// deduplication and the consumed-attempt ledger. Starts a new family only by
/// explicit construction. Trusted checkpoints are experimental and never publish.
pub struct Session {
    c: Config,
    version: Version,
    now: Tick,
    highest_id: Option<EventId>,
    attempts: u64,
    refits: u64,
    records: BTreeMap<EventId, Record>,
    incumbent: Option<Model>,
    incumbent_fit: Option<FitIdentity>,
    candidate: Option<Candidate>,
    ledger: Vec<LedgerEntry>,
}
impl Session {
    pub fn new(owner: u64, c: Config) -> Result<Self, Error> {
        if c.features == 0
            || c.features > 256
            || c.max_rows == 0
            || c.max_rows > 100_000
            || c.max_fit < c.min_fit
            || c.min_fit < 2
            || c.max_fit > c.max_rows
            || c.max_gate < c.min_gate
            || c.min_gate < 2
            || c.max_gate > c.max_rows
            || c.max_fit
                .checked_add(c.max_gate)
                .is_none_or(|n| n > c.max_rows)
            || c.min_class == 0
            || c.min_class > c.min_gate / 2
            || c.attempts == 0
            || c.attempts > 8
            || c.max_age == 0
            || c.pending_ttl == 0
            || c.trees == 0
            || c.trees > 256
            || c.depth == 0
            || c.depth > 8
            || matches!(c.objective,Objective::Huber(d) if !d.is_finite() || d<=0.)
        {
            return Err(Error::Config);
        }
        Ok(Self {
            c,
            version: Version {
                owner,
                generation: 0,
            },
            now: 0,
            highest_id: None,
            attempts: 0,
            refits: 0,
            records: BTreeMap::new(),
            incumbent: None,
            incumbent_fit: None,
            candidate: None,
            ledger: Vec::new(),
        })
    }
    pub fn version(&self) -> Version {
        self.version
    }
    pub fn attempts(&self) -> u64 {
        self.attempts
    }
    pub fn rows(&self) -> usize {
        self.records.len()
    }
    pub fn feature_values(&self) -> usize {
        self.records
            .values()
            .filter_map(|r| r.features.as_ref())
            .map(Vec::len)
            .sum()
    }
    pub fn predict(&self, x: ArrayView2<'_, f64>) -> Result<Array1<f64>, Error> {
        if x.ncols() != self.c.features {
            return Err(Error::Shape);
        }
        self.incumbent
            .as_ref()
            .ok_or(Error::NoIncumbent)?
            .predict(x)
    }
    /// IDs increase in observed-arrival order, not source event-time order. This
    /// makes deduplication explicit without treating late event-times as new IDs.
    /// Gate rows are scored by both owned models on the same immutable view before
    /// a label is admitted; their feature values are not retained.
    pub fn observe(
        &mut self,
        id: EventId,
        event: Tick,
        arrival: Tick,
        score: Tick,
        role: Role,
        x: &[f64],
    ) -> Result<(), Error> {
        if score < self.now || event > arrival || arrival > score || arrival < self.now {
            return Err(Error::Clock);
        }
        if self.highest_id.is_some_and(|v| id <= v) {
            return Err(Error::Identity);
        }
        if self.records.len() >= self.c.max_rows {
            return Err(Error::Capacity);
        }
        if x.len() != self.c.features {
            return Err(Error::Shape);
        }
        if x.iter().any(|v| !v.is_finite()) {
            return Err(Error::Domain);
        }
        let (features, pair) = match role {
            Role::Fit => {
                if self
                    .candidate
                    .as_ref()
                    .and_then(|c| c.plan)
                    .is_some_and(|p| arrival >= p.start && arrival < p.end)
                {
                    return Err(Error::Role);
                }
                (Some(x.to_vec()), None)
            }
            Role::Gate(id_c) => {
                let c = self.candidate.as_ref().ok_or(Error::NoCandidate)?;
                let r = c.ready.ok_or(Error::NotReady)?;
                let p = c.plan.ok_or(Error::Plan)?;
                if c.id != id_c
                    || c.version != self.version
                    || event <= r
                    || arrival <= r
                    || score <= r
                    || arrival < p.start
                    || score >= p.end
                    || c.gate.len() >= p.expected
                {
                    return Err(Error::Role);
                }
                let view =
                    ArrayView2::from_shape((1, self.c.features), x).map_err(|_| Error::Shape)?;
                let a = self
                    .incumbent
                    .as_ref()
                    .ok_or(Error::NoIncumbent)?
                    .predict(view.view())?[0];
                let b = c.model.predict(view.view())?[0];
                if !a.is_finite() || !b.is_finite() {
                    return Err(Error::Score);
                }
                (None, Some((self.version, a, b)))
            }
        };
        // Diagnostic fingerprint of exact ordered feature bits; not cryptographic
        // identity or proof of authoritative provenance. EventId remains unique.
        let row_fingerprint = x
            .iter()
            .flat_map(|v| v.to_bits().to_le_bytes())
            .fold(0xcbf29ce484222325u64, |h, b| {
                (h ^ u64::from(b)).wrapping_mul(0x100000001b3)
            });
        self.reserve_ledger(1)?;
        self.records.insert(
            id,
            Record {
                role,
                row_fingerprint,
                event,
                arrival,
                score,
                features,
                pair,
                label: None,
                corrected: false,
            },
        );
        if matches!(role, Role::Gate(_)) {
            self.candidate.as_mut().unwrap().gate.push(id);
        }
        self.highest_id = Some(id);
        self.now = score;
        self.record(
            score,
            LedgerKind::Observe {
                id,
                role,
                event,
                arrival,
                row_fingerprint,
            },
        );
        Ok(())
    }
    /// At is the actual observed availability, not the original event timestamp.
    /// Delayed labels may arrive in any event order. Terminal corrections are
    /// separately invalidated; they cannot replace original historical evidence.
    pub fn label(
        &mut self,
        id: EventId,
        at: Tick,
        value: f64,
        revision: u64,
        terminal: bool,
    ) -> Result<(), Error> {
        if at < self.now {
            return Err(Error::Clock);
        }
        if !value.is_finite()
            || matches!(self.c.objective, Objective::Binary) && value != 0. && value != 1.
            || matches!(self.c.objective, Objective::Poisson) && value < 0.
        {
            return Err(Error::Domain);
        }
        self.reserve_ledger(1)?;
        let r = self.records.get_mut(&id).ok_or(Error::Identity)?;
        if at < r.score
            || at - r.score >= self.c.pending_ttl
            || revision == 0
            || r.label
                .is_some_and(|l| l.terminal || revision <= l.revision)
        {
            return Err(Error::Label);
        }
        r.label = Some(Label {
            value,
            available: at,
            revision,
            terminal,
        });
        self.now = at;
        self.record(
            at,
            LedgerKind::Label {
                id,
                value,
                revision,
                terminal,
            },
        );
        Ok(())
    }
    pub fn invalidate_terminal(&mut self, id: EventId, at: Tick) -> Result<(), Error> {
        if at < self.now {
            return Err(Error::Clock);
        }
        self.reserve_ledger(1)?;
        let r = self.records.get_mut(&id).ok_or(Error::Identity)?;
        if !r.label.is_some_and(|l| l.terminal) {
            return Err(Error::Label);
        }
        r.corrected = true;
        self.now = at;
        self.record(at, LedgerKind::Correction { id });
        Ok(())
    }
    /// Report when an absence was discovered, not the missing event's original
    /// time. With no event-time identity on this legacy notice, any report
    /// received after gate start and before assessment conservatively invalidates
    /// the open cohort, even if discovery occurs after its label cutoff.
    pub fn untracked(&mut self, at: Tick) -> Result<(), Error> {
        if at < self.now {
            return Err(Error::Clock);
        }
        self.reserve_ledger(1)?;
        if let Some(c) = self.candidate.as_mut() {
            if c.plan.is_some_and(|p| at >= p.start) {
                c.untracked = true;
            }
        }
        self.now = at;
        self.record(at, LedgerKind::Untracked);
        Ok(())
    }
    fn snapshot(&self, t: Tick, ids: &[EventId]) -> Result<(Array2<f64>, Array1<f64>), Error> {
        if t < self.now {
            return Err(Error::Clock);
        }
        if ids.len() < self.c.min_fit
            || ids.len() > self.c.max_fit
            || !ids.windows(2).all(|w| w[0] < w[1])
        {
            return Err(Error::Role);
        }
        let mut xs = Vec::with_capacity(ids.len() * self.c.features);
        let mut ys = Vec::with_capacity(ids.len());
        for id in ids {
            let r = self.records.get(id).ok_or(Error::Identity)?;
            if r.role != Role::Fit || r.corrected {
                return Err(Error::Role);
            }
            let l = r
                .label
                .filter(|l| l.terminal && l.available <= t)
                .ok_or(Error::Label)?;
            xs.extend_from_slice(r.features.as_deref().ok_or(Error::Role)?);
            ys.push(l.value);
        }
        if matches!(self.c.objective, Objective::Binary) {
            let positives = ys.iter().filter(|v| **v == 1.).count();
            if positives < self.c.min_class || ys.len() - positives < self.c.min_class {
                return Err(Error::Role);
            }
        }
        Ok((
            Array2::from_shape_vec((ids.len(), self.c.features), xs).map_err(|_| Error::Shape)?,
            Array1::from_vec(ys),
        ))
    }
    /// Explicit maintainer refit, not candidate promotion. Busy candidates must
    /// be cancelled first. Refit preserves all role records and attempt budget.
    /// Failure leaves incumbent/version unchanged.
    pub fn refit(&mut self, t: Tick, ids: &[EventId]) -> Result<Version, Error> {
        if self.candidate.is_some() {
            return Err(Error::Busy);
        }
        if self.refits > self.c.attempts {
            return Err(Error::Budget);
        }
        let generation = self
            .version
            .generation
            .checked_add(1)
            .ok_or(Error::Budget)?;
        let (x, y) = self.snapshot(t, ids)?;
        self.reserve_ledger(1)?;
        self.refits += 1;
        let model = match Model::fit(self.c, x.view(), &y) {
            Ok(model) => model,
            Err(err) => {
                self.now = t;
                self.record(
                    t,
                    LedgerKind::RefitFailed {
                        fit: FitIdentity {
                            ids: ids.to_vec(),
                            at: t,
                        },
                    },
                );
                return Err(err);
            }
        };
        self.incumbent = Some(model);
        self.version.generation = generation;
        self.now = t;
        let fit = FitIdentity {
            ids: ids.to_vec(),
            at: t,
        };
        self.incumbent_fit = Some(fit.clone());
        self.record(
            t,
            LedgerKind::Refit {
                version: self.version,
                fit,
            },
        );
        Ok(self.version)
    }
    /// Consume an attempt before candidate fitting, including actual fit failures.
    /// Gate cannot open until a separate post-fit ready tick is explicitly logged.
    pub fn train_candidate(&mut self, t: Tick, ids: &[EventId]) -> Result<u64, Error> {
        if self.incumbent.is_none() {
            return Err(Error::NoIncumbent);
        }
        if self.candidate.is_some() {
            return Err(Error::Busy);
        }
        if self.attempts >= self.c.attempts {
            return Err(Error::Budget);
        }
        let (x, y) = self.snapshot(t, ids)?;
        self.reserve_ledger(3)?;
        self.attempts += 1;
        self.now = t;
        let id = self.attempts;
        self.record(
            t,
            LedgerKind::AttemptStart {
                id,
                version: self.version,
                fit: FitIdentity {
                    ids: ids.to_vec(),
                    at: t,
                },
            },
        );
        let model = match Model::fit(self.c, x.view(), &y) {
            Ok(model) => model,
            Err(err) => {
                self.record(t, LedgerKind::AttemptFailed { id });
                return Err(err);
            }
        };
        self.record(
            t,
            LedgerKind::FitCompleted {
                id,
                trees: model.trees(),
            },
        );
        self.candidate = Some(Candidate {
            id,
            version: self.version,
            snapshot: t,
            ready: None,
            fit: ids.to_vec(),
            model,
            plan: None,
            gate: Vec::new(),
            untracked: false,
        });
        Ok(id)
    }
    pub fn ready(&mut self, t: Tick, id: u64) -> Result<(), Error> {
        if t < self.now {
            return Err(Error::Clock);
        }
        self.reserve_ledger(1)?;
        let c = self.candidate.as_mut().ok_or(Error::NoCandidate)?;
        if c.id != id {
            return Err(Error::Identity);
        }
        if t <= c.snapshot || c.ready.is_some() {
            return Err(Error::NotReady);
        }
        c.ready = Some(t);
        self.now = t;
        self.record(t, LedgerKind::Ready { id });
        Ok(())
    }
    pub fn plan(&mut self, t: Tick, id: u64, p: Plan) -> Result<(), Error> {
        if t < self.now {
            return Err(Error::Clock);
        }
        self.reserve_ledger(1)?;
        let c = self.candidate.as_mut().ok_or(Error::NoCandidate)?;
        let r = c.ready.ok_or(Error::NotReady)?;
        if c.id != id {
            return Err(Error::Identity);
        }
        if c.plan.is_some()
            || p.start <= t
            || p.start <= r
            || p.end <= p.start
            || p.cutoff < p.end
            || p.expected > self.c.max_gate
            || p.expected < self.c.min_gate
        {
            return Err(Error::Plan);
        }
        c.plan = Some(p);
        self.now = t;
        self.record(t, LedgerKind::Plan { id, plan: p });
        Ok(())
    }
    pub fn cancel(&mut self, t: Tick, id: u64) -> Result<(), Error> {
        if t < self.now {
            return Err(Error::Clock);
        }
        if self.candidate.as_ref().ok_or(Error::NoCandidate)?.id != id {
            return Err(Error::Identity);
        }
        self.reserve_terminal()?;
        self.candidate = None;
        self.now = t;
        self.record(t, LedgerKind::Cancel { id });
        Ok(())
    }
    /// A fixed cohort and single look after cutoff. Brier for classification,
    /// squared response-scale loss for regression; descriptive, not inferential.
    /// Any missing, immature, corrected, stale or incomplete evidence abstains.
    /// Even favorable complete evidence returns ReviewRequired; no promotion.
    pub fn finish(&mut self, t: Tick, id: u64) -> Result<Assessment, Error> {
        if t < self.now {
            return Err(Error::Clock);
        }
        self.reserve_terminal()?;
        let c = self.candidate.as_ref().ok_or(Error::NoCandidate)?;
        if c.id != id {
            return Err(Error::Identity);
        }
        let p = c.plan.ok_or(Error::Plan)?;
        if t < p.cutoff {
            return Err(Error::NotMature);
        }
        let mut corrected = c.fit.iter().any(|id| self.records[id].corrected);
        let mut stale = false;
        let mut unknown = false;
        let mut pos = 0;
        let mut neg = 0;
        let mut a = 0.;
        let mut b = 0.;
        let mut evidence = Vec::with_capacity(c.gate.len());
        for row in &c.gate {
            let r = &self.records[row];
            let (version, inc, cand) = r.pair.unwrap();
            corrected |= r.corrected;
            stale |= t - r.score > self.c.max_age;
            let l = r.label.filter(|l| l.terminal && l.available <= p.cutoff);
            if let Some(l) = l {
                if l.value == 1. {
                    pos += 1;
                } else if l.value == 0. {
                    neg += 1;
                }
                a += (inc - l.value).powi(2);
                b += (cand - l.value).powi(2);
            } else {
                unknown = true;
            }
            evidence.push(Evidence {
                event_id: *row,
                row_fingerprint: r.row_fingerprint,
                event_time: r.event,
                arrival_time: r.arrival,
                score_time: r.score,
                incumbent: version,
                candidate: id,
                incumbent_prediction: inc,
                candidate_prediction: cand,
                label: l.map(|v| v.value),
                label_available: l.map(|v| v.available),
            });
        }
        let n = evidence.len();
        let d = if c.untracked {
            Disposition::Untracked
        } else if n != p.expected {
            Disposition::Missing
        } else if corrected {
            Disposition::Corrected
        } else if unknown {
            Disposition::Unknown
        } else if stale {
            Disposition::Stale
        } else if matches!(self.c.objective, Objective::Binary)
            && (pos < self.c.min_class || neg < self.c.min_class)
        {
            Disposition::InsufficientSupport
        } else if !a.is_finite() || !b.is_finite() {
            Disposition::InvalidLoss
        } else if b >= a {
            Disposition::Rejected
        } else {
            Disposition::ReviewRequired
        };
        let valid = matches!(d, Disposition::Rejected | Disposition::ReviewRequired);
        let result = Assessment {
            candidate: id,
            incumbent: c.version,
            disposition: d,
            fit_ids: c.fit.clone(),
            snapshot: c.snapshot,
            ready: c.ready.unwrap(),
            plan: p,
            evaluated_at: t,
            evidence,
            incumbent_loss: valid.then_some(a / n as f64),
            candidate_loss: valid.then_some(b / n as f64),
            attempt_limit: self.c.attempts,
            candidate_trees: c.model.trees(),
        };
        self.candidate = None;
        self.now = t;
        self.record(
            t,
            LedgerKind::Finish {
                assessment: result.clone(),
            },
        );
        Ok(result)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;
    fn config(objective: Objective) -> Config {
        Config {
            features: 1,
            max_rows: 64,
            max_fit: 16,
            max_gate: 8,
            min_fit: 4,
            min_gate: 2,
            min_class: 1,
            attempts: 3,
            max_age: 20,
            pending_ttl: 12,
            trees: 3,
            depth: 2,
            seed: 42,
            objective,
        }
    }
    fn y(o: Objective, x: f64) -> f64 {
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
    fn fit_rows(s: &mut Session, start: u64, time: u64, reverse: bool) -> Vec<u64> {
        // Distinct fit cohorts; reverse label arrival in ID order without retrocausality.
        let ids: Vec<_> = (start..start + 8).collect();
        for (i, id) in ids.iter().enumerate() {
            let x = if i % 2 == 0 { -1. } else { 1. };
            s.observe(*id, time, time + i as u64, time + i as u64, Role::Fit, &[x])
                .unwrap();
        }
        for i in (0..8).rev() {
            let x = if i % 2 == 0 { -1. } else { 1. };
            let yy = if reverse {
                y(s.c.objective, -x)
            } else {
                y(s.c.objective, x)
            };
            s.label(ids[i], time + 8 + (7 - i) as u64 / 2, yy, 1, true)
                .unwrap();
        }
        ids
    }
    fn setup(o: Objective) -> (Session, Vec<u64>, Vec<u64>) {
        let mut c = config(o);
        // TTL enlarged for this deterministic 8-row fixture (not a statistical requirement).
        c.pending_ttl = 24;
        let mut s = Session::new(7, c).unwrap();
        let a = fit_rows(&mut s, 1, 1, false);
        s.refit(16, &a).unwrap();
        let b = fit_rows(&mut s, 9, 17, true);
        (s, a, b)
    }
    fn open(s: &mut Session, fit: &[u64]) -> u64 {
        let id = s.train_candidate(32, fit).unwrap();
        assert_eq!(s.ready(32, id), Err(Error::NotReady));
        assert_eq!(
            s.plan(
                32,
                id,
                Plan {
                    start: 34,
                    end: 38,
                    cutoff: 40,
                    expected: 2
                }
            ),
            Err(Error::NotReady)
        );
        s.ready(33, id).unwrap();
        s.plan(
            33,
            id,
            Plan {
                start: 34,
                end: 38,
                cutoff: 40,
                expected: 2,
            },
        )
        .unwrap();
        id
    }
    fn gate_rows(s: &mut Session, id: u64) {
        assert_eq!(
            s.observe(17, 33, 34, 34, Role::Gate(id), &[-1.]),
            Err(Error::Role)
        );
        s.observe(17, 34, 34, 34, Role::Gate(id), &[-1.]).unwrap();
        s.observe(18, 35, 35, 35, Role::Gate(id), &[1.]).unwrap();
    }
    #[test]
    fn m005_native_paired_isolation_and_rejection_all_objectives() {
        for o in [
            Objective::Binary,
            Objective::Mse,
            Objective::Huber(1.),
            Objective::Poisson,
        ] {
            let (mut s, a, b) = setup(o);
            let probe = array![[-1.], [1.]];
            let before = s.predict(probe.view()).unwrap();
            let version = s.version();
            let id = open(&mut s, &b);
            gate_rows(&mut s, id);
            let label1 = y(o, -1.);
            let label2 = y(o, 1.);
            s.label(18, 36, label2, 1, true).unwrap();
            s.label(17, 38, label1, 1, true).unwrap();
            assert_eq!(s.finish(39, id), Err(Error::NotMature));
            let r = s.finish(40, id).unwrap();
            assert_eq!(r.disposition, Disposition::Rejected, "{o:?}: {r:?}");
            assert_eq!(r.fit_ids, b);
            assert_eq!(r.incumbent, version);
            assert_eq!(r.evidence.len(), 2);
            assert_eq!(
                r.evidence[0].incumbent_prediction.to_bits(),
                before[0].to_bits()
            );
            assert_eq!(
                r.evidence[1].incumbent_prediction.to_bits(),
                before[1].to_bits()
            );
            let oracle_a = r
                .evidence
                .iter()
                .map(|e| (e.label.unwrap() - e.incumbent_prediction).powi(2))
                .sum::<f64>()
                / 2.;
            let oracle_b = r
                .evidence
                .iter()
                .map(|e| (e.label.unwrap() - e.candidate_prediction).powi(2))
                .sum::<f64>()
                / 2.;
            assert_eq!(r.incumbent_loss, Some(oracle_a));
            assert_eq!(r.candidate_loss, Some(oracle_b));
            assert_eq!(s.predict(probe.view()).unwrap(), before);
            assert_eq!(s.version(), version);
            assert_eq!(s.feature_values(), 16);
            assert_eq!(s.train_candidate(41, &[1, 2, 17, 18]), Err(Error::Role));
            assert_eq!(s.attempts(), 1);
            s.refit(41, &a).unwrap();
            assert_eq!(s.version().generation, 2);
            assert_eq!(s.attempts(), 1);
            assert_eq!(s.predict(probe.view()).unwrap(), before);
            assert_eq!(s.finish(41, id), Err(Error::NoCandidate));
        }
    }
    #[test]
    fn m005_unknown_corrected_stale_missing_and_untracked() {
        for expected in [
            Disposition::Unknown,
            Disposition::Corrected,
            Disposition::Stale,
            Disposition::Missing,
            Disposition::Untracked,
            Disposition::InsufficientSupport,
        ] {
            let (mut s, _, b) = setup(Objective::Binary);
            let v = s.version();
            let probe = array![[-1.], [1.]];
            let before = s.predict(probe.view()).unwrap();
            let id = open(&mut s, &b);
            if expected == Disposition::Missing {
                s.observe(17, 34, 34, 34, Role::Gate(id), &[-1.]).unwrap();
            } else {
                gate_rows(&mut s, id);
            }
            s.label(17, 36, 0., 1, true).unwrap();
            if expected != Disposition::Missing {
                let terminal = expected != Disposition::Unknown;
                s.label(
                    18,
                    37,
                    if expected == Disposition::InsufficientSupport {
                        0.
                    } else {
                        1.
                    },
                    1,
                    terminal,
                )
                .unwrap();
            }
            if expected == Disposition::Corrected {
                s.invalidate_terminal(b[0], 38).unwrap();
            }
            if expected == Disposition::Untracked {
                s.untracked(38).unwrap();
            }
            let r = s
                .finish(
                    if expected == Disposition::Stale {
                        60
                    } else {
                        40
                    },
                    id,
                )
                .unwrap();
            assert_eq!(r.disposition, expected);
            assert!(r.incumbent_loss.is_none());
            assert_eq!(s.version(), v);
            assert_eq!(s.predict(probe.view()).unwrap(), before);
        }
    }
    #[test]
    fn m005_favorable_evidence_requires_review_and_no_reuse() {
        let (mut s, _, b) = setup(Objective::Mse);
        let v = s.version();
        let id = open(&mut s, &b);
        gate_rows(&mut s, id);
        s.label(17, 36, 3., 1, true).unwrap();
        s.label(18, 37, 1., 1, true).unwrap();
        let r = s.finish(40, id).unwrap();
        assert_eq!(r.disposition, Disposition::ReviewRequired);
        assert_eq!(s.version(), v);
        assert_eq!(s.finish(40, id), Err(Error::NoCandidate));
        let bytes = serde_json::to_vec(&r).unwrap();
        assert_eq!(serde_json::from_slice::<Assessment>(&bytes).unwrap(), r);
        // A persisted assessment is evidence only, not an ability to restore/publish.

        let id2 = s.train_candidate(41, &b).unwrap();
        s.cancel(42, id2).unwrap();
        let id3 = s.train_candidate(43, &b).unwrap();
        s.cancel(44, id3).unwrap();
        assert_eq!(s.train_candidate(45, &b), Err(Error::Budget));
    }
    #[test]
    fn m005_gate_label_changes_do_not_change_native_candidate() {
        let run = |first: f64, second: f64| {
            let (mut s, a, b) = setup(Objective::Mse);
            let id = open(&mut s, &b);
            assert_eq!(s.refit(34, &a), Err(Error::Busy));
            gate_rows(&mut s, id);
            s.label(17, 36, first, 1, true).unwrap();
            s.label(18, 37, second, 1, true).unwrap();
            s.finish(40, id).unwrap()
        };
        let a = run(1., 3.);
        let b = run(3., 1.);
        assert_eq!(a.candidate_trees, b.candidate_trees);
        for (p, q) in a.evidence.iter().zip(&b.evidence) {
            assert_eq!(
                p.candidate_prediction.to_bits(),
                q.candidate_prediction.to_bits()
            );
            assert_eq!(
                p.incumbent_prediction.to_bits(),
                q.incumbent_prediction.to_bits()
            );
        }
        assert_ne!(a.disposition, b.disposition);
    }
    #[test]
    fn m005_pending_and_resource_caps() {
        let mut c = config(Objective::Binary);
        c.max_rows = 16;
        c.max_fit = 8;
        let mut s = Session::new(9, c).unwrap();
        s.observe(1, 0, 1, 1, Role::Fit, &[0.]).unwrap();
        assert_eq!(
            s.observe(1, 0, 1, 1, Role::Fit, &[0.]),
            Err(Error::Identity)
        );
        s.label(1, 2, 0., 1, false).unwrap();
        assert_eq!(s.refit(3, &[1, 2, 3, 4]), Err(Error::Label));
        s.label(1, 3, 0., 2, true).unwrap();
        assert_eq!(s.refit(3, &[1]), Err(Error::Role));
        assert_eq!(s.label(1, 4, 1., 3, true), Err(Error::Label));
        for id in 2..=16 {
            s.observe(id, 0, 4, 4, Role::Fit, &[0.]).unwrap();
        }
        assert_eq!(s.rows(), 16);
        assert_eq!(s.feature_values(), 16);
        assert_eq!(
            s.observe(17, 4, 4, 4, Role::Fit, &[0.]),
            Err(Error::Capacity)
        );
        assert_eq!(s.label(16, 16, 1., 1, true), Err(Error::Label));
    }

    #[test]
    fn phase83_late_untracked_notice_abstains() {
        let (mut s, _, b) = setup(Objective::Binary);
        let id = open(&mut s, &b);
        gate_rows(&mut s, id);
        s.label(17, 36, 1., 1, true).unwrap();
        s.label(18, 37, 0., 1, true).unwrap();
        // The caller has discovered missed source evidence after the planned
        // cutoff, but before scoring the single assessment. The old API has
        // no actual event-time argument, so this notice cannot safely be ignored.
        s.untracked(41).unwrap();
        assert_eq!(
            s.finish(41, id).unwrap().disposition,
            Disposition::Untracked
        );
    }
}
