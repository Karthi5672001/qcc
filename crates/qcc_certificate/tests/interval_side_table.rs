//! Level-3 per-class interval side tables: explicit layout, validation,
//! rejection of malformed bytes, and keying by the record's `parent_id`.

use qcc_certificate::{
    ClassInterval, INTERVAL_ENTRY_SIZE, INTERVAL_TABLE_HEADER_SIZE, INTERVAL_TABLE_MAGIC,
    INTERVAL_TABLE_VERSION, IntervalCertificate, IntervalSideTable, PauliChannel, SideTableError,
    exact_class_weights, interval_certificate_record_with_table, sampled_interval_certificate,
};
use qcc_qec::{PauliString, StabilizerCode};
use rand_chacha::ChaCha8Rng;
use rand_chacha::rand_core::SeedableRng;

fn repetition() -> StabilizerCode {
    StabilizerCode::repetition(3).unwrap()
}

fn zero_syndrome_intervals(seed: u64, samples: usize) -> IntervalCertificate {
    let code = repetition();
    let channel = PauliChannel {
        p_x: 0.2,
        p_y: 0.0,
        p_z: 0.0,
    };
    let summary = exact_class_weights(&code, &[false, false], &channel).unwrap();
    let total: f64 = summary.class_weights.iter().sum();
    let weights: Vec<f64> = summary.class_weights.iter().map(|w| w / total).collect();
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    sampled_interval_certificate(&weights, samples, 0.05, &mut rng)
}

#[test]
fn side_table_round_trips_and_matches_the_level_3_record() {
    let code = repetition();
    let intervals = zero_syndrome_intervals(9, 4096);
    let syndrome = [false, false];
    let correction = PauliString::identity(3);
    let (cert, table) = interval_certificate_record_with_table(
        &code,
        &intervals,
        0,
        &syndrome,
        &correction,
        777,
        4242,
        250,
    )
    .unwrap();
    cert.validate(250).unwrap();
    cert.check_integrity(&syndrome, &correction).unwrap();
    assert_eq!(cert.parent_id, 4242);
    assert_eq!(table.parent_id, cert.parent_id);
    assert_eq!(table.len(), intervals.intervals.len());
    assert!(table.len() >= 2);
    table.validate().unwrap();
    for (class, &(lo, hi)) in intervals.intervals.iter().enumerate() {
        let (stored_lo, stored_hi) = table.for_class(class as u32).expect("class present");
        assert!((stored_lo - lo).abs() < 2e-5, "{stored_lo} vs {lo}");
        assert!((stored_hi - hi).abs() < 2e-5, "{stored_hi} vs {hi}");
        assert!(stored_lo <= stored_hi);
        assert!((0.0..=1.0).contains(&stored_lo) && (0.0..=1.0).contains(&stored_hi));
    }
    assert!(table.for_class(7).is_none());

    let bytes = table.to_le_bytes().unwrap();
    assert_eq!(
        bytes.len(),
        INTERVAL_TABLE_HEADER_SIZE + table.len() * INTERVAL_ENTRY_SIZE
    );
    assert_eq!(&bytes[0..4], &INTERVAL_TABLE_MAGIC);
    assert_eq!(bytes[4], INTERVAL_TABLE_VERSION);
    assert_eq!(&bytes[5..8], &[0, 0, 0]);
    assert_eq!(&bytes[8..12], &4242u32.to_le_bytes());
    assert_eq!(&bytes[12..16], &(table.len() as u32).to_le_bytes());
    // Entry 0 reserved word is zero at offset 16 + 12.
    assert_eq!(
        &bytes[INTERVAL_TABLE_HEADER_SIZE + 12..INTERVAL_TABLE_HEADER_SIZE + 16],
        &[0; 4]
    );

    let decoded = IntervalSideTable::from_le_bytes(&bytes).unwrap();
    assert_eq!(decoded, table);
    assert_eq!(decoded.parent_id, cert.parent_id);
}

#[test]
fn side_table_rejects_malformed_serialized_bytes() {
    let code = repetition();
    let intervals = zero_syndrome_intervals(9, 4096);
    let (_, table) = interval_certificate_record_with_table(
        &code,
        &intervals,
        0,
        &[false, false],
        &PauliString::identity(3),
        777,
        55,
        250,
    )
    .unwrap();
    let bytes = table.to_le_bytes().unwrap();

    assert_eq!(
        IntervalSideTable::from_le_bytes(&bytes[..8]),
        Err(SideTableError::Truncated)
    );

    let mut bad = bytes.clone();
    bad[0] = b'X';
    assert!(matches!(
        IntervalSideTable::from_le_bytes(&bad),
        Err(SideTableError::BadMagic(_))
    ));

    let mut bad = bytes.clone();
    bad[4] = 2;
    assert_eq!(
        IntervalSideTable::from_le_bytes(&bad),
        Err(SideTableError::UnsupportedVersion(2))
    );

    let mut bad = bytes.clone();
    bad[6] = 1;
    assert_eq!(
        IntervalSideTable::from_le_bytes(&bad),
        Err(SideTableError::NonZeroReserved("header"))
    );

    let mut short = bytes.clone();
    short.pop();
    assert_eq!(
        IntervalSideTable::from_le_bytes(&short),
        Err(SideTableError::Truncated)
    );

    let mut long = bytes.clone();
    long.push(0);
    assert_eq!(
        IntervalSideTable::from_le_bytes(&long),
        Err(SideTableError::LengthMismatch {
            declared: table.len(),
            actual: long.len()
        })
    );

    let mut bad = bytes.clone();
    let entry0 = INTERVAL_TABLE_HEADER_SIZE;
    bad[entry0 + 12] = 1;
    assert_eq!(
        IntervalSideTable::from_le_bytes(&bad),
        Err(SideTableError::NonZeroReserved("entry"))
    );

    // Out-of-range entry 0.
    let mut bad = bytes.clone();
    bad[entry0 + 4..entry0 + 8].copy_from_slice(&(-1i32).to_le_bytes());
    bad[entry0 + 8..entry0 + 12].copy_from_slice(&65_536i32.to_le_bytes());
    assert_eq!(
        IntervalSideTable::from_le_bytes(&bad),
        Err(SideTableError::OutOfRange {
            class: 0,
            lower_q16: -1,
            upper_q16: 65_536
        })
    );

    // Invert entry 0: lower > upper.

    let mut bad = bytes.clone();
    bad[entry0 + 4..entry0 + 8].copy_from_slice(&40_000i32.to_le_bytes());
    bad[entry0 + 8..entry0 + 12].copy_from_slice(&30_000i32.to_le_bytes());
    assert_eq!(
        IntervalSideTable::from_le_bytes(&bad),
        Err(SideTableError::InvertedInterval {
            class: 0,
            lower_q16: 40_000,
            upper_q16: 30_000
        })
    );

    // Duplicate class: rewrite the second entry's class to 0 and widen its
    // interval so only the duplicate check fails.
    let mut bad = bytes.clone();
    let entry1 = INTERVAL_TABLE_HEADER_SIZE + INTERVAL_ENTRY_SIZE;
    bad[entry1..entry1 + 4].copy_from_slice(&0u32.to_le_bytes());
    bad[entry1 + 4..entry1 + 8].copy_from_slice(&0i32.to_le_bytes());
    bad[entry1 + 8..entry1 + 12].copy_from_slice(&65_536i32.to_le_bytes());
    assert_eq!(
        IntervalSideTable::from_le_bytes(&bad),
        Err(SideTableError::DuplicateClass(0))
    );
}

#[test]
fn side_table_clamps_intervals_and_validates_direct_construction() {
    let intervals = IntervalCertificate {
        intervals: vec![(-0.2, 1.4), (0.25, 0.5)],
        confidence: 0.95,
        ess: 100,
    };
    let table = IntervalSideTable::from_intervals(3, &intervals);
    assert_eq!(table.parent_id, 3);
    assert_eq!(table.for_class(0), Some((0.0, 1.0)));
    assert_eq!(table.for_class(1), Some((0.25, 0.5)));
    table.validate().unwrap();
    let decoded = IntervalSideTable::from_le_bytes(&table.to_le_bytes().unwrap()).unwrap();
    assert_eq!(decoded, table);

    let empty = IntervalSideTable::from_intervals(
        0,
        &IntervalCertificate {
            intervals: Vec::new(),
            confidence: 0.9,
            ess: 1,
        },
    );
    assert!(empty.is_empty());
    let bytes = empty.to_le_bytes().unwrap();
    assert_eq!(bytes.len(), INTERVAL_TABLE_HEADER_SIZE);
    assert_eq!(IntervalSideTable::from_le_bytes(&bytes).unwrap(), empty);

    let duplicate = IntervalSideTable {
        parent_id: 1,
        entries: vec![
            ClassInterval {
                class: 0,
                lower_q16: 0,
                upper_q16: 100,
            },
            ClassInterval {
                class: 0,
                lower_q16: 0,
                upper_q16: 200,
            },
        ],
    };
    assert_eq!(duplicate.validate(), Err(SideTableError::DuplicateClass(0)));
    assert_eq!(
        duplicate.to_le_bytes(),
        Err(SideTableError::DuplicateClass(0))
    );

    let out_of_range = IntervalSideTable {
        parent_id: 1,
        entries: vec![ClassInterval {
            class: 0,
            lower_q16: -1,
            upper_q16: 100,
        }],
    };
    assert!(matches!(
        out_of_range.validate(),
        Err(SideTableError::OutOfRange { class: 0, .. })
    ));
}
