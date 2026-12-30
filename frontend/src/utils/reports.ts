import type {
  ClassifyResponse,
  HABForecastResponse,
  HABPredictResponse,
} from '../types/api';

const API_BASE = import.meta.env.VITE_API_BASE_URL ?? '';

function triggerDownload(blob: Blob, filename: string): void {
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  URL.revokeObjectURL(url);
}

export function downloadTextReport(content: string, filename: string, mime = 'text/markdown;charset=utf-8'): void {
  triggerDownload(new Blob([content], { type: mime }), filename);
}

export function downloadJsonReport(data: unknown, filename: string): void {
  triggerDownload(
    new Blob([JSON.stringify(data, null, 2)], { type: 'application/json;charset=utf-8' }),
    filename,
  );
}

export function getReportExportUrl(path: string): string {
  return `${API_BASE}${path}`;
}

export function buildPhytoMarkdownReport(result: ClassifyResponse): string {
  const now = new Date().toISOString();
  const top3Lines = result.top3
    .map(
      (t, i) =>
        `| ${i + 1} | *${t.label}* | ${t.taxonomic_level} | ${t.group} | ${(t.probability * 100).toFixed(2)}% | ${t.is_low_support ? 'Low (<100)' : 'Standard'} |`,
    )
    .join('\n');

  return `# Phytoplankton Classification Report

- **Report Generated (UTC):** ${now}
- **Record ID:** ${result.classification_id ?? 'Not persisted'}
- **Uploaded Filename:** ${result.filename}
- **Model:** ${result.model_name} (\`${result.model_artifact}\`)
- **Decision Status:** ${result.display_label}
- **Top Known Taxon:** *${result.predicted_label}* (${(result.confidence * 100).toFixed(2)}% softmax)
- **Taxonomic Level / Group:** ${result.taxonomic_level} / ${result.ecological_group}
- **Low-Support Class (<100 clusters):** ${result.is_low_support ? 'Yes' : 'No'}
- **Ecological / HAB Note:** ${result.hab_note}

## Unknown-Taxa Rejection Check
- **Method:** \`${result.ood.method}\` (${result.ood.direction})
- **Score:** ${result.ood.score.toFixed(4)}
- **Threshold:** ${result.ood.threshold.toFixed(4)}
- **Rejected as Uncertain:** ${result.is_uncertain ? 'Yes — Review Manually' : 'No — Accepted as Known'}

## Top-3 Class Probabilities
| Rank | Taxon | Level | Group | Probability | Support |
|---:|---|---|---|---:|---|
${top3Lines}

## Preprocessing & Grad-CAM
- **Input Size / Strategy:** 224×224 RGB (\`pad_to_square_white_border_then_bicubic_resize\`, pixel range \`[0, 255]\`)
- **Grad-CAM Target Layer:** \`${result.gradcam_layer ?? 'N/A'}\` (${result.gradcam_dimensions ? `${result.gradcam_dimensions[0]}×${result.gradcam_dimensions[1]} px` : 'N/A'})

## Limitations
- ${result.dataset_scope_note}
- ${result.ood.limitation}
- Grad-CAM indicates model spatial attention only; it does not replace expert taxonomic microscopy confirmation.
`;
}

export function buildHabRiskMarkdownReport(
  result: HABPredictResponse,
  stationId?: string,
  recordedDate?: string,
): string {
  const now = new Date().toISOString();
  const probRows = Object.entries(result.probabilities)
    .map(([k, v]) => `| ${k} | ${(v * 100).toFixed(2)}% |`)
    .join('\n');

  return `# HAB Biomass-Proxy Risk Assessment Report

- **Report Generated (UTC):** ${now}
- **Prediction ID:** ${result.prediction_id ?? 'Not persisted'}
- **Station / Date:** ${stationId || 'Manual Entry'} / ${recordedDate || 'Not specified'}
- **Model Used:** ${result.model_name} (${result.feature_set}, \`${result.artifact_file}\`)
- **Fallback Used:** ${result.used_fallback ? `Yes (${result.fallback_reason ?? 'Core fallback'})` : 'No'}
- **Predicted Biomass-Proxy Risk Tier:** **${result.risk_level}** (confidence: ${(result.confidence * 100).toFixed(2)}%)
- **Computed Molar DIN:SRP Ratio:** ${result.computed_molar_din_srp_ratio !== null ? result.computed_molar_din_srp_ratio.toFixed(2) : 'Unavailable (missing DIN or SRP)'}

## Class Probabilities (Chlorophyll-a Biomass Proxy)
| Risk Tier | Probability |
|---|---:|
${probRows}

## Disclaimer & Limitations
- ${result.disclaimer}
${result.limitations.map((l) => `- ${l}`).join('\n')}
`;
}

export function buildHabForecastMarkdownReport(result: HABForecastResponse): string {
  const now = new Date().toISOString();
  const historyRows = result.history_points_used
    .map(
      (pt) =>
        `| ${pt.recorded_date} | ${pt.role} | ${pt.chlorophyll_a_ug_L !== null ? `${pt.chlorophyll_a_ug_L.toFixed(2)} µg/L` : 'Missing'} |`,
    )
    .join('\n');

  const retroSection = result.actual_next_observation
    ? `## Retrospective Evaluation Only (NOT Available at Forecast Time)
> **Scientific Integrity Notice:** The observed measurement below occurred **after** the forecast origin date (\`${result.origin_date}\`) and was **never** supplied as a model input feature.

- **Observed Next Visit Date:** ${result.actual_next_observation.recorded_date} (actual gap: ${result.actual_next_observation.actual_gap_days} days)
- **Observed Chlorophyll-a:** ${result.actual_next_observation.chlorophyll_a_ug_L.toFixed(2)} µg/L (${result.actual_next_observation.risk_level})
- **Signed Forecast Error (Predicted − Actual):** ${result.actual_next_observation.error_ug_L.toFixed(2)} µg/L`
    : `## Retrospective Evaluation
- No subsequent observed measurement exists in the database for post-hoc comparison.`;

  return `# Chlorophyll-a Rolling One-Step-Ahead Forecast Report

- **Report Generated (UTC):** ${now}
- **Prediction ID:** ${result.prediction_id ?? 'Not persisted'}
- **Monitoring Station:** ${result.station_id}
- **Forecast Origin Date (Cutoff):** ${result.origin_date}
- **Estimated Target Date:** ${result.estimated_target_date} (horizon: ${result.horizon_days} days)
- **Model Used:** ${result.model_name} (\`${result.artifact_file}\`)
- **Predicted Chlorophyll-a:** **${result.predicted_chlorophyll_a_ug_L.toFixed(2)} µg/L**
- **Derived Biomass-Proxy Risk Tier:** **${result.derived_risk_level}**
- **Persistence Baseline (at Origin):** ${result.persistence_baseline_ug_L.toFixed(2)} µg/L

## Forecast-Time Historical Inputs (Strictly ≤ Origin Date)
| Date | Role | Chlorophyll-a |
|---|---|---:|
${historyRows}

${retroSection}

## Limitations
- ${result.note}
${result.limitations.map((l) => `- ${l}`).join('\n')}
`;
}
