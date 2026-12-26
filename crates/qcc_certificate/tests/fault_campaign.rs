//! Seeded decoder-state fault-injection campaign: determinism, coverage of
//! every fault class, check-driven detection/impact, and aggregate summary.

use qcc_certificate::{
    FaultCampaignConfig, FaultClass, FaultDetection, FaultEvent, FaultImpact, run_fault_campaign,
    wilson_interval,
};
use qcc_qec::StabilizerCode;
use rand_chacha::ChaCha8Rng;
use rand_chacha::rand_core::SeedableRng;

fn repetition() -> StabilizerCode {
    StabilizerCode::repetition(5).unwrap()
}

fn run(seed: u64) -> qcc_certificate::FaultCampaignReport {
    let code = repetition();
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    run_fault_campaign(&code, &FaultCampaignConfig::default(), &mut rng).unwrap()
}

#[test]
fn campaign_is_deterministic_and_serializes_every_event() {
    let a = run(2026);
    let b = run(2026);
    assert_eq!(a.events, b.events);
    assert_eq!(a.summary, b.summary);
    assert_eq!(a.queue, b.queue);
    let c = run(2027);
    assert_ne!(a.events, c.events, "different seeds should differ");

    assert_eq!(a.events.len(), a.summary.total);
    for (i, event) in a.events.iter().enumerate() {
        assert_eq!(event.event_id, i as u64, "event ids are monotone");
        event.validate().unwrap();
        let bytes = event.to_le_bytes();
        assert_eq!(FaultEvent::try_from_le_bytes(&bytes).unwrap(), *event);
    }
}

#[test]
fn campaign_covers_every_fault_class_with_check_driven_outcomes() {
    let report = run(2026);
    let rounds = FaultCampaignConfig::default().rounds;
    let summary = &report.summary;
    assert_eq!(rounds, 24);

    // Every class contributes events; interface adds one 48-event sweep per
    // round, the other five classes one event per round.
    for class in FaultClass::ALL {
        assert!(
            summary.by_class[class.as_u8() as usize] > 0,
            "class {} missing",
            class.name()
        );
    }
    assert_eq!(
        summary.by_class[FaultClass::Interface.as_u8() as usize],
        48 * rounds
    );
    for class in [
        FaultClass::Memory,
        FaultClass::Message,
        FaultClass::StaleData,
        FaultClass::Control,
        FaultClass::Timeout,
    ] {
        assert_eq!(
            summary.by_class[class.as_u8() as usize],
            rounds,
            "{} should have one event per round",
            class.name()
        );
    }
    assert_eq!(report.events.len(), 53 * rounds);

    // Memory: internal decision-register bit flips are silent and change the
    // committed logical class.
    for event in report
        .events
        .iter()
        .filter(|e| e.fault_class == FaultClass::Memory)
    {
        assert_eq!(event.detection, FaultDetection::Silent);
        assert_eq!(event.impact, FaultImpact::Logical);
    }

    // Message: a single-qubit flip on the transmitted correction always
    // changes the repetition(5) syndrome, so residual verification detects it.
    for event in report
        .events
        .iter()
        .filter(|e| e.fault_class == FaultClass::Message)
    {
        assert_eq!(event.detection, FaultDetection::Detected);
        assert_eq!(event.impact, FaultImpact::None);
    }

    // Stale data can never produce a logical-impact event: if the stale
    // certificate passes integrity against the current syndrome, the
    // syndromes match and the deterministic greedy decoder gives the same
    // class.
    let stale: Vec<_> = report
        .events
        .iter()
        .filter(|e| e.fault_class == FaultClass::StaleData)
        .collect();
    assert!(
        stale
            .iter()
            .any(|e| e.detection == FaultDetection::Detected)
    );
    assert!(stale.iter().all(|e| e.impact != FaultImpact::Logical));

    // Control: dropping the correction is caught unless the syndrome is zero,
    // in which case the identity was already the baseline correction.
    let control: Vec<_> = report
        .events
        .iter()
        .filter(|e| e.fault_class == FaultClass::Control)
        .collect();
    assert!(
        control
            .iter()
            .any(|e| e.detection == FaultDetection::Detected)
    );
    assert!(control.iter().all(|e| e.impact != FaultImpact::Logical));

    // Timeout: the injected +400-cycle spike exceeds the 250-cycle deadline,
    // so every timeout injection is detected with a positive latency delta.
    let timeout: Vec<_> = report
        .events
        .iter()
        .filter(|e| e.fault_class == FaultClass::Timeout)
        .collect();
    assert_eq!(timeout.len(), rounds);
    for event in &timeout {
        assert_eq!(event.detection, FaultDetection::Detected);
        assert_eq!(event.impact, FaultImpact::None);
        assert!(event.latency_delta > 0, "timeout latency delta");
    }

    // Interface sweep contributes both detected and silent corruptions, some
    // of them logical-impacting decision fields.
    let interface: Vec<_> = report
        .events
        .iter()
        .filter(|e| e.fault_class == FaultClass::Interface)
        .collect();
    assert!(
        interface
            .iter()
            .any(|e| e.detection == FaultDetection::Detected)
    );
    assert!(
        interface
            .iter()
            .any(|e| e.detection == FaultDetection::Silent)
    );
    assert!(interface.iter().any(|e| e.impact == FaultImpact::Logical));

    // Summary accounting matches the event log.
    assert_eq!(summary.detected + summary.silent, summary.total);
    assert_eq!(
        summary.impact_none + summary.impact_corrected + summary.impact_logical,
        summary.total
    );
    let silent_logical = report
        .events
        .iter()
        .filter(|e| e.detection == FaultDetection::Silent && e.impact == FaultImpact::Logical)
        .count();
    assert_eq!(summary.silent_logical, silent_logical);
    assert!(summary.silent_logical > 0);

    // Wilson intervals bracket the point estimates.
    let (lo, hi) = summary.silent_rate_interval().unwrap();
    let point = summary.silent as f64 / summary.total as f64;
    assert!(lo <= point && point <= hi);
    let (lo, hi) = summary.silent_logical_rate_interval().unwrap();
    let point = summary.silent_logical as f64 / summary.total as f64;
    assert!(lo <= point && point <= hi);
    assert_eq!(
        (lo, hi),
        wilson_interval(summary.silent_logical, summary.total, 1.96)
    );

    println!(
        "campaign rounds={rounds} total={} detected={} silent={} silent_logical={} logical={} memory_silent_logical={}",
        summary.total,
        summary.detected,
        summary.silent,
        summary.silent_logical,
        summary.impact_logical,
        summary.by_class[FaultClass::Memory.as_u8() as usize],
    );

    // The fault-free queue is stable and meets its deadline under defaults.
    assert_eq!(report.queue.jobs, rounds);
    assert!(report.queue.stable);
    assert_eq!(report.queue.missed_deadlines, 0);
}

#[test]
fn campaign_validates_configuration_and_code() {
    let code = repetition();
    let mut rng = ChaCha8Rng::seed_from_u64(1);
    for bad in [
        FaultCampaignConfig {
            rounds: 0,
            ..Default::default()
        },
        FaultCampaignConfig {
            arrival_interval: 0,
            ..Default::default()
        },
        FaultCampaignConfig {
            timeout_extra_cycles: 0,
            ..Default::default()
        },
    ] {
        assert!(run_fault_campaign(&code, &bad, &mut rng).is_err());
    }
    // Steane is a hyperedge code for greedy matching.
    let steane = StabilizerCode::steane().unwrap();
    assert!(run_fault_campaign(&steane, &FaultCampaignConfig::default(), &mut rng).is_err());
}
