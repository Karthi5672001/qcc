//! Per-operation duration model.

use crate::ScheduleError;
use qcc_core::GateKind;

/// Durations (in arbitrary consistent time units) for every gate kind,
/// measurement, and reset.
///
/// Barriers, `if`, and `endif` markers take zero time; they only impose
/// synchronization/control constraints handled by the scheduler.
#[derive(Clone, Debug, PartialEq)]
pub struct TimingModel {
    gates: [f64; GateKind::COUNT as usize],
    measure: f64,
    reset: f64,
    decode: f64,
}

impl TimingModel {
    /// Uniform model with separate one-qubit, two-qubit, measurement, and reset
    /// durations.
    pub fn uniform(one_qubit: f64, two_qubit: f64, measure: f64, reset: f64) -> Self {
        let mut gates = [0.0; GateKind::COUNT as usize];
        for kind in GateKind::ALL {
            gates[kind as usize] = if kind.arity() == 1 {
                one_qubit
            } else {
                two_qubit
            };
        }
        Self {
            gates,
            measure,
            reset,
            decode: 0.0,
        }
    }

    /// Every gate, measurement, and reset takes one time unit.
    ///
    /// This matches the unit-duration depth metric, except that barriers can
    /// add synchronization constraints.
    pub fn unit() -> Self {
        Self::uniform(1.0, 1.0, 1.0, 1.0)
    }

    /// Duration of a unitary gate kind.
    pub fn gate_duration(&self, kind: GateKind) -> f64 {
        self.gates[kind as usize]
    }

    /// Duration of a measurement.
    pub fn measure_duration(&self) -> f64 {
        self.measure
    }

    /// Duration of a reset.
    pub fn reset_duration(&self) -> f64 {
        self.reset
    }

    /// Override the duration of one gate kind.
    pub fn with_gate_duration(mut self, kind: GateKind, duration: f64) -> Self {
        self.gates[kind as usize] = duration;
        self
    }

    /// Override the measurement duration.
    pub fn with_measure_duration(mut self, duration: f64) -> Self {
        self.measure = duration;
        self
    }

    /// Override the reset duration.
    pub fn with_reset_duration(mut self, duration: f64) -> Self {
        self.reset = duration;
        self
    }

    /// Duration of a certificate decode point (classical service time).
    /// Defaults to zero in [`TimingModel::uniform`]; set it explicitly to
    /// model decoder latency in a schedule.
    pub fn decode_duration(&self) -> f64 {
        self.decode
    }

    /// Override the decode-point duration.
    pub fn with_decode_duration(mut self, duration: f64) -> Self {
        self.decode = duration;
        self
    }

    /// Validate that every duration is finite and non-negative.
    pub fn validate(&self) -> Result<(), ScheduleError> {
        for kind in GateKind::ALL {
            let d = self.gate_duration(kind);
            if !d.is_finite() || d < 0.0 {
                return Err(ScheduleError::InvalidDuration {
                    op: kind.name(),
                    value: d,
                });
            }
        }
        if !self.measure.is_finite() || self.measure < 0.0 {
            return Err(ScheduleError::InvalidDuration {
                op: "measure",
                value: self.measure,
            });
        }
        if !self.reset.is_finite() || self.reset < 0.0 {
            return Err(ScheduleError::InvalidDuration {
                op: "reset",
                value: self.reset,
            });
        }
        if !self.decode.is_finite() || self.decode < 0.0 {
            return Err(ScheduleError::InvalidDuration {
                op: "decode",
                value: self.decode,
            });
        }
        Ok(())
    }
}

impl Default for TimingModel {
    fn default() -> Self {
        Self::unit()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn uniform_and_overrides() {
        let m = TimingModel::uniform(0.5, 2.0, 3.0, 4.0);
        assert_eq!(m.gate_duration(GateKind::H), 0.5);
        assert_eq!(m.gate_duration(GateKind::U3), 0.5);
        assert_eq!(m.gate_duration(GateKind::Cx), 2.0);
        assert_eq!(m.measure_duration(), 3.0);
        assert_eq!(m.reset_duration(), 4.0);
        let m = m
            .with_gate_duration(GateKind::Rz, 0.0)
            .with_measure_duration(5.0)
            .with_reset_duration(6.0);
        assert_eq!(m.gate_duration(GateKind::Rz), 0.0);
        assert_eq!(m.measure_duration(), 5.0);
        assert_eq!(m.reset_duration(), 6.0);
        m.validate().unwrap();
        assert!(
            TimingModel::uniform(-1.0, 1.0, 1.0, 1.0)
                .validate()
                .is_err()
        );
        assert!(
            TimingModel::uniform(f64::NAN, 1.0, 1.0, 1.0)
                .validate()
                .is_err()
        );
    }
}
