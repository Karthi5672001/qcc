//! Level-4 fault-event records: layout, validation, connection to the record
//! fault sweep, and summaries with Wilson intervals.

use qcc_certificate::fault::{FaultSummary, fault_events_from_record_sweep};
use qcc_certificate::{
    Certificate, FAULT_EVENT_SIZE, FaultClass, FaultDetection, FaultError, FaultEvent, FaultImpact,
    LEVEL_CLASS, STATUS_OK, flags, q16_16, record_fault_sweep, wilson_interval,
};
use qcc_qec::PauliString;

fn sample_certificate() -> (Certificate, Vec<bool>, PauliString) {
    let syndrome = vec![true, false, true, false, false, true];
    let correction = PauliString::parse("XIIZIII").unwrap();
    let mut cert = Certificate::new();
    cert.level = LEVEL_CLASS;
    cert.status = STATUS_OK;
    cert.flags = flags::RESIDUAL_OK;
    cert.primal_cost = q16_16(1.0);
    cert.dual_bound = q16_16(0.5);
    cert.model_id = 0xABCD;
    cert.syndrome_crc = qcc_certificate::syndrome_crc(&syndrome);
    cert.correction_crc = qcc_certificate::correction_crc(&correction);
    cert.validate(100).unwrap();
    cert.check_integrity(&syndrome, &correction).unwrap();
    (cert, syndrome, correction)
}

#[test]
fn fault_event_is_32_bytes_with_expected_layout() {
    assert_eq!(std::mem::size_of::<FaultEvent>(), FAULT_EVENT_SIZE);
    assert_eq!(FAULT_EVENT_SIZE, 32);
    assert_eq!(std::mem::offset_of!(FaultEvent, event_id), 0);
    assert_eq!(std::mem::offset_of!(FaultEvent, round_id), 8);
    assert_eq!(std::mem::offset_of!(FaultEvent, fault_class), 12);
    assert_eq!(std::mem::offset_of!(FaultEvent, location), 13);
    assert_eq!(std::mem::offset_of!(FaultEvent, detection), 14);
    assert_eq!(std::mem::offset_of!(FaultEvent, impact), 15);
    assert_eq!(std::mem::offset_of!(FaultEvent, latency_delta), 16);
    assert_eq!(std::mem::offset_of!(FaultEvent, reserved), 18);
    assert_eq!(std::mem::offset_of!(FaultEvent, gap_before), 20);
    assert_eq!(std::mem::offset_of!(FaultEvent, gap_after), 24);
    assert_eq!(std::mem::offset_of!(FaultEvent, syndrome_crc), 28);
}

#[test]
fn fault_event_round_trips_and_rejects_invalid_enums() {
    let event = FaultEvent {
        event_id: 0x0102_0304_0506_0708,
        round_id: 7,
        fault_class: FaultClass::Timeout,
        location: 3,
        detection: FaultDetection::Silent,
        impact: FaultImpact::Logical,
        latency_delta: 9,
        reserved: 1,
        gap_before: -32_768,
        gap_after: 65_536,
        syndrome_crc: 0xDEAD_BEEF,
    };
    event.validate().unwrap();
    let bytes = event.to_le_bytes();
    assert_eq!(bytes[12], 4, "Timeout discriminant");
    assert_eq!(bytes[14], 1, "Silent discriminant");
    assert_eq!(bytes[15], 2, "Logical discriminant");
    let decoded = FaultEvent::try_from_le_bytes(&bytes).unwrap();
    assert_eq!(decoded, event);

    let mut bad = bytes;
    bad[12] = 9;
    assert_eq!(
        FaultEvent::try_from_le_bytes(&bad),
        Err(FaultError::UnknownFaultClass(9))
    );
    let mut bad = bytes;
    bad[14] = 7;
    assert_eq!(
        FaultEvent::try_from_le_bytes(&bad),
        Err(FaultError::UnknownDetection(7))
    );
    let mut bad = bytes;
    bad[15] = 5;
    assert_eq!(
        FaultEvent::try_from_le_bytes(&bad),
        Err(FaultError::UnknownImpact(5))
    );

    // All classes/detections/impacts are known values.
    for class in FaultClass::ALL {
        assert_eq!(FaultClass::from_u8(class.as_u8()), Some(class));
    }
    assert_eq!(FaultDetection::from_u8(2), None);
    assert_eq!(FaultImpact::from_u8(3), None);
}

#[test]
fn record_sweep_maps_to_fault_events() {
    let (cert, syndrome, correction) = sample_certificate();
    let sweep = record_fault_sweep(&cert, &syndrome, &correction, 100);
    let events = fault_events_from_record_sweep(&cert, &syndrome, &correction, 100, 9);

    assert_eq!(events.len(), 48);
    let detected = events
        .iter()
        .filter(|e| e.detection == FaultDetection::Detected)
        .count();
    let silent = events
        .iter()
        .filter(|e| e.detection == FaultDetection::Silent)
        .count();
    assert_eq!(detected, sweep.detected);
    assert_eq!(silent, sweep.silent);
    assert_eq!(detected + silent, 48);
    assert!(silent > 0);

    for event in &events {
        assert_eq!(event.fault_class, FaultClass::Memory);
        assert_eq!(event.round_id, 9);
        assert_eq!(event.syndrome_crc, cert.syndrome_crc);
        assert_eq!(event.gap_before, cert.gap());
        event.validate().unwrap();
        assert_eq!(
            FaultEvent::try_from_le_bytes(&event.to_le_bytes()).unwrap(),
            *event,
            "fault event must round-trip"
        );
        if event.detection == FaultDetection::Detected {
            assert_eq!(
                event.impact,
                FaultImpact::None,
                "detected faults are rejected"
            );
            assert_eq!(event.gap_after, cert.gap());
        }
    }

    // Clearing RESIDUAL_OK (byte 4, bit 0) is silent and changes the flags
    // field, a decision-relevant field: it must be classified as Logical.
    let flags_event = events.iter().find(|e| e.location == 4).unwrap();
    assert_eq!(flags_event.detection, FaultDetection::Silent);
    assert_eq!(flags_event.impact, FaultImpact::Logical);

    // Some metadata bytes are silent without changing decision fields.
    assert!(
        events
            .iter()
            .any(|e| e.detection == FaultDetection::Silent && e.impact == FaultImpact::None)
    );

    // CRC bytes are detected.
    for offset in [36u8, 37, 38, 39, 40, 41, 42, 43] {
        let e = events.iter().find(|e| e.location == offset).unwrap();
        assert_eq!(e.detection, FaultDetection::Detected);
    }
}

#[test]
fn fault_summary_and_wilson_intervals() {
    let (cert, syndrome, correction) = sample_certificate();
    let events = fault_events_from_record_sweep(&cert, &syndrome, &correction, 100, 1);
    let summary = FaultSummary::from_events(&events);
    assert_eq!(summary.total, 48);
    assert_eq!(summary.detected + summary.silent, 48);
    assert_eq!(summary.by_class[FaultClass::Memory.as_u8() as usize], 48);
    assert_eq!(summary.by_class[FaultClass::Timeout.as_u8() as usize], 0);
    assert_eq!(
        summary.impact_none + summary.impact_corrected + summary.impact_logical,
        48
    );
    assert_eq!(summary.impact_corrected, 0);
    assert_eq!(
        summary.silent_logical,
        events
            .iter()
            .filter(|e| e.detection == FaultDetection::Silent && e.impact == FaultImpact::Logical)
            .count()
    );

    let (lo, hi) = summary.silent_rate_interval().unwrap();
    let p = summary.silent as f64 / summary.total as f64;
    assert!(lo <= p && p <= hi && hi <= 1.0 && lo >= 0.0);
    let (lo2, hi2) = summary.silent_logical_rate_interval().unwrap();
    let p2 = summary.silent_logical as f64 / summary.total as f64;
    assert!(lo2 <= p2 && p2 <= hi2);

    // Empty summaries have no interval.
    assert!(FaultSummary::default().silent_rate_interval().is_none());
}

#[test]
fn wilson_interval_known_values() {
    let (lo, hi) = wilson_interval(48, 48, 1.96);
    assert!(lo > 0.9 && lo < 1.0);
    assert!((hi - 1.0).abs() < 1e-12, "upper clamps to 1, got {hi}");

    let (lo, hi) = wilson_interval(0, 100, 1.96);
    assert_eq!(lo, 0.0);
    assert!(
        hi > 0.0 && hi < 0.06,
        "upper bound for 0/100 is about 0.037: {hi}"
    );

    let (lo, hi) = wilson_interval(50, 100, 1.96);
    assert!(lo < 0.5 && 0.5 < hi);
    assert!((lo - 0.4038).abs() < 0.01, "lower ~0.404, got {lo}");
    assert!((hi - 0.5962).abs() < 0.01, "upper ~0.596, got {hi}");

    assert_eq!(wilson_interval(0, 0, 1.96), (0.0, 1.0));
}
