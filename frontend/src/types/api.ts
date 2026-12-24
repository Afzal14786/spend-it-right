export type ContentFormatPref = "any" | "short" | "long_form";
export type RiskProfile = "conservative" | "balanced" | "growth";
export type ConflictSeverity = "info" | "warning" | "critical";

export type PushbackActionType =
  | "reoptimize"
  | "explain_creator"
  | "compare_creator"
  | "explain_plan"
  | "clarify";

export interface CampaignConstraints {
  budget_inr: number;
  target_niches: string[];
  preferred_format: ContentFormatPref;
  risk_profile: RiskProfile;
  max_creator_budget_share: number;
  min_creators: number;
  max_creators: number;
  exclude_creator_ids: string[];
  lock_creator_ids: string[];
  avoid_flagged_creators: boolean;
  avoid_keywords: string[];
  audience_notes: string;
}

export interface PlanGenerateRequest {
  goal_prompt: string;
  budget_inr?: number | null;
  constraints?: CampaignConstraints | null;
}

export interface TrendSignalView {
  topic_id: string;
  topic_label: string;
  status: string;
  forecast_growth_pct: number;
  trend_multiplier: number;
  rationale: string;
}

export interface IntelPredictionView {
  baseline_median_views: number;
  pred_views_low: number;
  pred_views_med: number;
  pred_views_high: number;
  expected_lift_vs_usual_pct: number;
  interval_width_ratio: number;
  topic_sample_count: number;
  format_sample_count: number;
  confidence_label: string;
  uncertainty_note: string;
}

export interface AuditorSignalView {
  audit_status: string;
  trust_score: number;
  audit_haircut: number;
  brand_fit_score: number;
  brand_safety_status: string;
  style_tags: string[];
  verification_notes: string[];
}

export interface AgentConflictDetail {
  conflict_type: string;
  severity: ConflictSeverity;
  agents_involved: string[];
  summary: string;
  resolution_policy: string;
  impact_note: string;
}

export interface CreatorAllocationCard {
  creator_id: string;
  display_handle: string;
  niche: string;
  creator_tier: string;
  dominant_format: string;
  posts_booked: number;
  price_per_post_inr: number;
  total_spend_inr: number;
  budget_share_pct: number;
  is_price_simulated: boolean;
  expected_views_low: number;
  expected_views_med: number;
  expected_views_high: number;
  effective_cpv_1k_inr: number;
  role_label: string;
  why_selected: string;
  composite_utility_score: number;
  trend_signal: TrendSignalView;
  intel_signal: IntelPredictionView;
  auditor_signal: AuditorSignalView;
  conflicts: AgentConflictDetail[];
}

export interface RunnerUpCreator {
  creator_id: string;
  display_handle: string;
  niche: string;
  creator_tier: string;
  dominant_format: string;
  price_per_post_inr: number;
  is_price_simulated: boolean;
  expected_views_low: number;
  expected_views_med: number;
  expected_views_high: number;
  effective_cpv_1k_inr: number;
  trend_status: string;
  audit_status: string;
  brand_fit_score: number;
  exclusion_reason: string;
  trade_off_note: string;
}

export interface PlanDiffChange {
  creator_id: string;
  display_handle: string;
  change_type: "added" | "removed" | "posts_increased" | "posts_decreased";
  previous_posts: number;
  new_posts: number;
  spend_delta_inr: number;
}

export interface PlanDiffSummary {
  previous_budget_inr: number;
  new_budget_inr: number;
  spend_delta_inr: number;
  expected_views_low_delta: number;
  expected_views_med_delta: number;
  expected_views_high_delta: number;
  blended_cpv_delta_inr: number;
  changes: PlanDiffChange[];
  summary_line: string;
}

export interface PlanSummaryMetrics {
  budget_inr: number;
  total_spend_inr: number;
  unspent_budget_inr: number;
  budget_utilization_pct: number;
  num_creators: number;
  total_posts: number;
  total_views_low: number;
  total_views_med: number;
  total_views_high: number;
  blended_cpv_1k_inr: number;
  flagged_creators_count: number;
  conflicts_resolved_count: number;
  is_pricing_simulated: boolean;
  pricing_disclosure: string;
}

export interface CampaignPlanResponse {
  plan_id: string;
  generated_at_utc: string;
  as_of_cutoff_t0: string;
  goal_prompt: string;
  interpreted_brief: string;
  constraints_used: CampaignConstraints;
  summary: PlanSummaryMetrics;
  allocations: CreatorAllocationCard[];
  runner_ups: RunnerUpCreator[];
  portfolio_risks: string[];
  conflicts_overview: string[];
  diff_from_previous: PlanDiffSummary | null;
  approval_brief_markdown: string;
}

export interface ChatTurn {
  role: "user" | "assistant";
  content: string;
}

export interface PushbackRequest {
  plan_id?: string | null;
  message: string;
  current_goal_prompt?: string;
  current_constraints?: CampaignConstraints | null;
  previous_plan?: CampaignPlanResponse | null;
  history?: ChatTurn[];
}

export interface PushbackActionSummary {
  action_type: PushbackActionType;
  applied_changes: string[];
  target_creator_handles: string[];
  used_llm: boolean;
}

export interface CreatorSpotlight {
  creator_id: string;
  display_handle: string;
  niche: string;
  creator_tier: string;
  dominant_format: string;
  price_per_post_inr: number;
  is_price_simulated: boolean;
  is_in_current_plan: boolean;
  posts_in_current_plan: number;
  trend_signal: TrendSignalView;
  intel_signal: IntelPredictionView;
  auditor_signal: AuditorSignalView;
  conflicts: AgentConflictDetail[];
  comparison_verdict: string;
}

export interface PushbackResponse {
  reply_markdown: string;
  action: PushbackActionSummary;
  updated_plan: CampaignPlanResponse | null;
  creator_spotlight: CreatorSpotlight | null;
  grounding_note: string;
}

export interface HealthStatusResponse {
  status: "ok" | "degraded";
  app_name: string;
  app_version: string;
  as_of_cutoff_t0: string;
  catalog_loaded: boolean;
  num_creators: number;
  models_loaded: Record<string, boolean>;
  gemini_configured: boolean;
}

export interface CatalogCreatorItem {
  creator_id: string;
  display_handle: string;
  niche: string;
  creator_tier: string;
  dominant_format: string;
  pre_t0_post_count: number;
  pre_t0_median_views: number;
  price_per_post_inr: number;
  is_price_simulated: boolean;
  primary_topic_label: string;
  trend_status: string;
  audit_status: string;
  trust_score: number;
  brand_safety_status: string;
}

export interface CreatorsListResponse {
  total_matched: number;
  returned: number;
  valid_niches: string[];
  pricing_disclosure: string;
  creators: CatalogCreatorItem[];
}

export interface TrendTopicForecast {
  topic_id: string;
  niche: string;
  topic_label: string;
  status: string;
  forecast_growth_pct: number;
  volume_growth_pct: number;
  views_per_post_growth_pct: number;
  trend_multiplier: number;
  top_keywords: string[];
}

export interface TrendsListResponse {
  as_of_cutoff_t0: string;
  count: number;
  topics: TrendTopicForecast[];
}

export interface MetricBlock {
  log_mae: number;
  log_rmse: number;
  mdape_pct: number;
  spearman_r: number;
}

export interface ValidationReportData {
  as_of_cutoff_t0: string;
  all_checks_passed: boolean;
  check1_temporal_split: {
    passed: boolean;
    train_end_date: string;
    cutoff_date_t0: string;
    num_creators_catalog: number;
    num_posts_catalog: number;
    splits: Record<
      string,
      {
        post_count: number;
        creator_count: number;
        min_published_at: string;
        max_published_at: string;
      }
    >;
    leakage_guardrails: string[];
  };
  check2_baselines: {
    full_test_set: {
      n_posts: number;
      influencer_intel_lgbm: MetricBlock;
      baseline_recent_median: MetricBlock;
      baseline_recent_mean: MetricBlock;
    };
    stratified_llm_slice: {
      n_posts: number;
      llm_model: string;
      influencer_intel_lgbm: MetricBlock;
      baseline_recent_median: MetricBlock;
      baseline_recent_mean: MetricBlock;
      baseline_llm_zero_shot: MetricBlock;
      lgbm_win_rate_vs_llm_pct: number;
      lgbm_win_rate_vs_recent_median_pct: number;
    };
  };
  check3_calibration: {
    passed: boolean;
    target_coverage_pct: number;
    cqr_offset_log_space: number;
    raw_test_coverage_pct: number;
    cqr_test_coverage_pct: number;
    below_interval_pct: number;
    above_interval_pct: number;
    per_niche: Array<{
      niche: string;
      n_posts: number;
      raw_coverage_pct: number;
      cqr_coverage_pct: number;
    }>;
  };
  check4_backtest: {
    budget_per_campaign_inr: number;
    summary_across_6_niches: {
      campaigns_tested: number;
      copilot_wins: number;
      win_rate_pct: number;
      aggregate_views_lift_pct: number;
      aggregate_copilot_cpv_1k_inr: number;
      aggregate_baseline_cpv_1k_inr: number;
    };
    prediction_sensitivity_check: {
      scenario: string;
      plan_changed: boolean;
      creators_dropped_count: number;
      creators_added_count: number;
      budget_reallocated_inr: number;
    };
    campaigns: Array<{
      scenario: string;
      copilot_won: boolean;
      realized_views_lift_pct: number;
      spend_it_right: {
        realized_total_views: number;
        realized_cpv_per_1k_inr: number;
      };
      most_followed_baseline: {
        realized_total_views: number;
        realized_cpv_per_1k_inr: number;
      };
    }>;
  };
  failure_mode_diagnostics: {
    key_takeaways: string[];
  };
}

export interface ValidationMetricsResponse {
  as_of_cutoff_t0: string;
  all_checks_passed: boolean;
  report: ValidationReportData;
}
