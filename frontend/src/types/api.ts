export type RouteId = 'dashboard' | 'classifier' | 'hab' | 'history' | 'models';

export type RiskLevel = 'Low' | 'Moderate' | 'High';

export interface DatabaseStatus {
  connected: boolean;
  dialect: string;
  tables: string[];
  error: string | null;
}

export interface ModelArtifactStatus {
  module: string;
  name: string;
  artifact_file: string;
  loaded: boolean;
  status: 'not_trained' | 'ready';
  planned_phase: string;
}

export interface HealthResponse {
  status: 'ok' | 'degraded';
  service: string;
  version: string;
  environment: string;
  timestamp: string;
  phase: string;
  database: DatabaseStatus;
  models: ModelArtifactStatus[];
}

export interface StatsResponse {
  total_classifications: number;
  total_water_readings: number;
  total_hab_predictions: number;
  high_risk_alerts: number;
  models_ready: number;
  models_total: number;
}

export interface HABPredictRequest {
  station_id?: string | null;
  recorded_date?: string | null;
  model_mode: 'auto' | 'best' | 'core';
  ctd_temp?: number | null;
  ctd_dissolved_oxygen?: number | null;
  nitrate_nitrite?: number | null;
  soluble_reactive_p?: number | null;
  total_p?: number | null;
  ammonia?: number | null;
  ctd_specific_conductivity?: number | null;
  turbidity?: number | null;
  secchi_depth?: number | null;
}

export interface HABPredictResponse {
  prediction_id: number | null;
  risk_level: RiskLevel;
  probabilities: Record<string, number>;
  confidence: number;
  model_name: string;
  feature_set: string;
  artifact_file: string;
  used_fallback: boolean;
  fallback_reason: string | null;
  computed_molar_din_srp_ratio: number | null;
  disclaimer: string;
  limitations: string[];
  saved_to_history: boolean;
}

export interface HABForecastRequest {
  station_id: string;
  origin_date?: string | null;
  horizon_days: number;
}

export interface ForecastHistoryPoint {
  recorded_date: string;
  chlorophyll_a_ug_L: number | null;
  role: 'lag2' | 'lag1' | 'origin';
}

export interface ActualNextObservation {
  recorded_date: string;
  chlorophyll_a_ug_L: number;
  risk_level: RiskLevel;
  actual_gap_days: number;
  error_ug_L: number;
}

export interface HABForecastResponse {
  prediction_id: number | null;
  station_id: string;
  origin_date: string;
  estimated_target_date: string;
  horizon_days: number;
  predicted_chlorophyll_a_ug_L: number;
  derived_risk_level: RiskLevel;
  persistence_baseline_ug_L: number;
  model_name: string;
  best_overall_including_persistence: string | null;
  artifact_file: string;
  history_points_used: ForecastHistoryPoint[];
  actual_next_observation: ActualNextObservation | null;
  note: string;
  limitations: string[];
  saved_to_history: boolean;
}

export interface CSVUploadResponse {
  filename: string;
  batch_id: string;
  saved_upload_path: string;
  total_rows: number;
  imported_rows: number;
  duplicate_rows: number;
  rejected_rows: number;
  warnings: string[];
  errors_sample: { row_number: number; reason: string }[];
}

export interface StationSummary {
  station_id: string;
  reading_count: number;
  chla_valid_count: number;
  min_date: string | null;
  max_date: string | null;
  forecast_eligible_origins: number;
}

export interface TrendPoint {
  recorded_date: string;
  station_id: string;
  depth_category: string;
  source: string;
  temperature_c: number | null;
  dissolved_oxygen: number | null;
  nitrate: number | null;
  phosphate: number | null;
  total_p: number | null;
  ammonia: number | null;
  specific_conductivity: number | null;
  turbidity: number | null;
  secchi_depth: number | null;
  chlorophyll_a: number | null;
  np_ratio: number | null;
  proxy_risk: RiskLevel | null;
}

export interface TrendsResponse {
  station_id: string | null;
  depth_category: string;
  total_points: number;
  points: TrendPoint[];
  summary: {
    chla_valid_count: number;
    chla_mean: number | null;
    chla_median: number | null;
    chla_max: number | null;
    risk_counts: Record<RiskLevel, number>;
  };
}

export interface HABHistoryItem {
  id: number;
  created_at: string;
  mode: string;
  risk_level: string;
  probabilities: Record<string, number>;
  predicted_chlorophyll_a: number | null;
  horizon_note: string | null;
  model_version: string;
  station_id: string | null;
  recorded_date: string | null;
  temperature_c: number | null;
  dissolved_oxygen: number | null;
  nitrate: number | null;
  phosphate: number | null;
  chlorophyll_a: number | null;
}

export interface HABHistoryResponse {
  total: number;
  items: HABHistoryItem[];
}

export interface ClassificationTopKItem {
  index: number;
  label: string;
  probability: number;
  taxonomic_level: string;
  group: string;
  hab_note: string;
  is_low_support: boolean;
}

export interface OODRejectionInfo {
  method: string;
  score: number;
  threshold: number;
  direction: 'higher_is_known' | 'lower_is_known';
  is_uncertain: boolean;
  status_label: string;
  limitation: string;
}

export interface ClassifyResponse {
  classification_id: number | null;
  filename: string;
  image_url: string;
  gradcam_url: string | null;
  display_label: string;
  predicted_label: string;
  predicted_index: number;
  confidence: number;
  taxonomic_level: string;
  ecological_group: string;
  hab_note: string;
  is_low_support: boolean;
  is_uncertain: boolean;
  top3: ClassificationTopKItem[];
  ood: OODRejectionInfo;
  preprocessing: Record<string, unknown>;
  gradcam_layer: string | null;
  gradcam_dimensions: number[] | null;
  model_name: string;
  model_artifact: string;
  dataset_scope_note: string;
  saved_to_history: boolean;
}

export interface ClassifierClassInfo {
  index: number;
  label: string;
  slug: string;
  taxonomic_level: string;
  is_low_support: boolean;
  group: string;
  hab_note: string;
}

export interface ClassifierClassesResponse {
  dataset: string;
  revision_sha: string;
  doi: string;
  licence: string;
  taxonomy_scope: string;
  num_classes: number;
  low_support_classes_lt_100: string[];
  excluded_known_gap_note: string;
  ood_method: string;
  ood_threshold: number;
  ood_limitation: string;
  classes: ClassifierClassInfo[];
}

export interface ClassificationHistoryItem {
  id: number;
  created_at: string;
  filename: string;
  image_url: string;
  gradcam_url: string | null;
  predicted_species: string;
  display_label: string;
  ecological_group: string | null;
  confidence: number;
  is_uncertain: boolean;
  top3: { index?: number; label: string; probability: number; group?: string; is_low_support?: boolean }[];
  model_version: string;
}

export interface ClassificationHistoryResponse {
  total: number;
  items: ClassificationHistoryItem[];
}

export interface PhytoClassifierMetricsPayload {
  metrics: {
    model_name: string;
    dataset: string;
    revision_sha: string;
    num_classes: number;
    test_sample_count: number;
    test_top1_accuracy: number;
    test_top3_accuracy: number;
    test_macro_f1: number;
    test_high_support_15_macro_f1: number;
    test_low_support_5_macro_f1: number;
    low_support_classes_lt_100: string[];
    test_weighted_f1: number;
    ood_rejection_comparison: Record<
      string,
      {
        val_auroc: number;
        threshold: number;
        val_unk_rej: number;
        test_auroc: number;
        test_unknown_rejection_rate: number;
        test_known_false_rejection_rate: number;
      }
    >;
    flagged_aphanocapsa_separate?: {
      score: number;
      rejected_at_threshold: boolean;
      predicted_known_class: string;
    };
  };
  confidence_threshold: {
    selected_method: string;
    temperature: number;
    threshold: number;
    direction: string;
    validation_unknown_rejection_rate: number;
    test_unknown_rejection_rate: number;
    test_known_false_rejection_rate: number;
    limitation: string;
  } | null;
  training_summary: {
    best_model_name: string;
    artifact_file: string;
    selection_criterion: string;
    random_seed: number;
    hardware_detected: string;
    tensorflow_version: string;
    python_version: string;
    dataset_repo: string;
    dataset_revision_sha: string;
    dataset_doi: string;
    dataset_licence: string;
    class_weights_used: boolean;
    train_imbalance_ratio: number;
    batch_size: number;
    epochs_config: Record<string, number>;
    validation_comparison: Record<
      string,
      {
        val_accuracy: number;
        val_macro_f1: number;
        val_high_support_15_macro_f1: number;
        val_low_support_5_macro_f1: number;
        val_weighted_f1: number;
        val_top3_accuracy: number;
        train_seconds: number;
      }
    >;
  } | null;
}

export interface OverviewSummary {
  module_1: {
    total_scans: number;
    accepted_known: number;
    uncertain_rejected: number;
    group_breakdown: Record<string, number>;
    recent_scans: {
      id: number;
      filename: string;
      display_label: string;
      confidence: number;
      is_uncertain: boolean;
      created_at: string | null;
    }[];
  };
  module_2: {
    total_surface_readings: number;
    station_count: number;
    date_min: string | null;
    date_max: string | null;
    chla_valid_count: number;
    chla_mean_ug_L: number | null;
    chla_max_ug_L: number | null;
    proxy_risk_tier_counts: Record<RiskLevel, number>;
    total_predictions: number;
    prediction_mode_counts: Record<string, number>;
    recent_predictions: {
      id: number;
      mode: string;
      station_id: string | null;
      recorded_date: string | null;
      risk_level: string;
      predicted_chlorophyll_a: number | null;
      created_at: string | null;
    }[];
  };
}

export interface ModelsMetricsResponse {
  hab_classifier: {
    trained_at_utc: string;
    sample_counts: Record<string, number>;
    selected_model: {
      artifact_file: string;
      model_name: string;
      feature_set: string;
      feature_names: string[];
      val_metrics: {
        accuracy: number;
        macro_f1: number;
        high_risk_recall: number;
        high_risk_precision: number;
        confusion_matrix: number[][];
        sample_count: number;
      };
      test_metrics: {
        accuracy: number;
        macro_f1: number;
        high_risk_recall: number;
        high_risk_precision: number;
        confusion_matrix: number[][];
        sample_count: number;
        per_class: Record<string, { precision: number; recall: number; f1: number; support: number }>;
      };
      test_microcystin_crosscheck: Record<
        string,
        { n_predicted_with_mc: number; n_mc_gt_1_ug_L: number; pct_mc_gt_1_ug_L: number }
      >;
    };
    validation_comparison_all_9: {
      feature_set: string;
      model: string;
      val_metrics: { accuracy: number; macro_f1: number; high_risk_recall: number };
    }[];
    bdl_sensitivity_val: Record<string, { accuracy: number; macro_f1: number; high_risk_recall: number }>;
    limitations: string[];
  } | null;
  hab_forecaster: {
    trained_at_utc: string;
    max_gap_days: number;
    horizon_stats: Record<
      string,
      { n_pairs: number; min_days: number; median_days: number; mean_days: number; max_days: number }
    >;
    saved_ml_artifact: { artifact_file: string; model_name: string };
    validation_metrics: Record<
      string,
      {
        sample_count: number;
        ug_L: { mae: number; rmse: number; r2: number };
        log1p: { mae: number; rmse: number; r2: number };
        derived_next_step_risk: { macro_f1: number; high_risk_recall: number };
      }
    >;
    test_metrics_2021_2022: Record<
      string,
      {
        sample_count: number;
        ug_L: { mae: number; rmse: number; r2: number };
        log1p: { mae: number; rmse: number; r2: number };
        derived_next_step_risk: { macro_f1: number; high_risk_recall: number };
      }
    >;
    limitations: string[];
  } | null;
  phytoplankton_classifier: PhytoClassifierMetricsPayload | null;
}
