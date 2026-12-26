//! Composed decoder-failure budget: union bound over logical risk, silent
//! logical decoder-fault rate (Wilson upper bound) and queue timeout rate.

use qcc_certificate::{
    FaultCampaignConfig, FaultSummary, QueueConfig, compose_failure_budget, run_fault_campaign,
    simulate_queue, wilson_interval,
};
use qcc_qec::StabilizerCode;
use rand_chacha::ChaCha8Rng;
use rand_chacha::rand_core::SeedableRng;

#[test]
fn budget_uses_wilson_upper_bound_and_queue_misses() {
    let summary = FaultSummary {
        total: 100,
        silent_logical: 3,
        ..Default::default()
    };
    let (_, upper) = wilson_interval(3, 100, 1.96);
    // 20 clean rounds with one 300-cycle spike: exactly the jobs whose
    // arrival-to-completion latency exceeds 50 cycles miss the deadline.
    let mut services = vec![8u32; 20];
    services[5] = 300;
    let queue = simulate_queue(&services, QueueConfig::new(10, 1, 50));
    assert!(queue.missed_deadlines > 0);

    let budget = compose_failure_budget(0.10, Some(&summary), &queue);
    assert_eq!(budget.logical_risk, 0.10);
    assert_eq!(budget.fault_rate_upper, upper);
    assert!(budget.fault_rate_upper > 0.03, "upper bound exceeds 3/100");
    assert_eq!(
        budget.timeout_rate,
        queue.missed_deadlines as f64 / queue.jobs as f64
    );
    assert!((budget.total - (0.10 + upper + budget.timeout_rate)).abs() < 1e-12);
    assert!(budget.total <= 1.0);
    assert!(budget.total >= budget.logical_risk);
    assert!(budget.total >= budget.fault_rate_upper);
    assert!(budget.total >= budget.timeout_rate);
    assert!(budget.meets_target(budget.total));
    assert!(!budget.meets_target(budget.total - 1e-6));
    assert!(!budget.meets_target(f64::NAN));
}

#[test]
fn budget_clamps_terms_and_handles_empty_inputs() {
    let empty_queue = simulate_queue(&[], QueueConfig::new(10, 1, 20));
    let empty_summary = FaultSummary::default();
    let b = compose_failure_budget(0.25, Some(&empty_summary), &empty_queue);
    assert_eq!(b.logical_risk, 0.25);
    assert_eq!(b.fault_rate_upper, 0.0);
    assert_eq!(b.timeout_rate, 0.0);
    assert_eq!(b.total, 0.25);
    assert!(b.meets_target(0.25));
    assert!(!b.meets_target(0.24));

    let no_summary = compose_failure_budget(0.25, None, &empty_queue);
    assert_eq!(no_summary, b);

    let nan_risk = compose_failure_budget(f64::NAN, None, &empty_queue);
    assert_eq!(nan_risk.total, 0.0);
    let negative = compose_failure_budget(-1.0, None, &empty_queue);
    assert_eq!(negative.logical_risk, 0.0);

    // Saturated terms clamp to one.
    let all_faults = FaultSummary {
        total: 10,
        silent_logical: 10,
        ..Default::default()
    };
    let overloaded = simulate_queue(&[100u32; 10], QueueConfig::new(5, 1, 20));
    assert_eq!(overloaded.missed_deadlines, 10);
    let saturated = compose_failure_budget(0.9, Some(&all_faults), &overloaded);
    assert_eq!(saturated.logical_risk, 0.9);
    assert_eq!(saturated.fault_rate_upper, 1.0);
    assert_eq!(saturated.timeout_rate, 1.0);
    assert_eq!(saturated.total, 1.0);
    assert!(saturated.meets_target(1.0));
    assert!(!saturated.meets_target(0.999));
}

#[test]
fn campaign_summary_composes_into_a_budget() {
    let code = StabilizerCode::repetition(5).unwrap();
    let mut rng = ChaCha8Rng::seed_from_u64(2026);
    let report = run_fault_campaign(&code, &FaultCampaignConfig::default(), &mut rng).unwrap();
    let budget = compose_failure_budget(0.05, Some(&report.summary), &report.queue);
    let (_, upper) = wilson_interval(report.summary.silent_logical, report.summary.total, 1.96);
    assert_eq!(budget.fault_rate_upper, upper);
    assert_eq!(
        budget.timeout_rate,
        report.queue.missed_deadlines as f64 / report.queue.jobs as f64
    );
    assert!((budget.total - (0.05 + upper + budget.timeout_rate)).abs() < 1e-12);
    assert!(budget.total > 0.05);
    assert!(budget.total <= 1.0);
}
