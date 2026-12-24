import React, { useState } from 'react';
import { Info, ShieldCheck, AlertTriangle, TrendingUp, Sliders } from 'lucide-react';

const formatOrdinal = (val) => {
  if (val == null || isNaN(val)) return '—';
  const n = Math.round(val);
  const s = ['th', 'st', 'nd', 'rd'];
  const v = n % 100;
  return n + (s[(v - 20) % 10] || s[v] || s[0]);
};

const ResultsSidebar = ({ routeData, timingData, searchParams }) => {
  if (!routeData) return null;

  const isUnsupported = routeData.status === 'unsupported';
  const isPartial = routeData.status === 'partial';
  const isSupported = routeData.status === 'supported';

  // 1. UNSUPPORTED DOMAIN VIEW
  if (isUnsupported) {
    const rtiSites = routeData.evidence?.rti_sites_within_2km || [];

    return (
      <div className="results-panel">
        <div className="warning-banner" style={{ background: 'rgba(234, 179, 8, 0.15)', borderColor: '#eab308', color: '#facc15', display: 'flex', alignItems: 'center' }}>
          <Info size={16} style={{ marginRight: '6px', flexShrink: 0 }} /> Unsupported Prediction Domain
        </div>

        <div className="result-section">
          <div className="result-label">Status</div>
          <span className="risk-badge-large" style={{ background: '#334155', color: '#94a3b8', border: '1px solid #475569' }}>
            Out of Domain
          </span>
        </div>

        <div style={{
          background: 'var(--bg-card, #16213e)',
          padding: '14px',
          borderRadius: '8px',
          border: '1px solid var(--border-default, #2a3b5c)',
          fontSize: '13px',
          lineHeight: '1.6',
          color: '#cbd5e1',
          marginBottom: '16px'
        }}>
          <p style={{ margin: '0 0 10px 0', fontWeight: '600', color: '#f8fafc' }}>
            Why are predictive scores unavailable for this route?
          </p>
          <p style={{ margin: '0 0 8px 0' }}>
            {routeData.reason || "No validated data for this region."}
          </p>
          <p style={{ margin: '0', fontSize: '12px', color: '#94a3b8' }}>
            RoadSafe enforces rigorous data integrity. The system strictly refuses to extrapolate machine learning models or fabricate risk metrics on roads without verified ground-truth crash observation surfaces.
          </p>
        </div>

        {/* NH-52 RTI EVIDENCE (IF PRESENT) */}
        {rtiSites.length > 0 && (
          <div className="blackspot-warning-section" style={{ marginBottom: '16px', background: 'rgba(56, 189, 248, 0.1)', borderColor: '#38bdf8' }}>
            <div className="result-label" style={{ color: '#38bdf8', display: 'flex', alignItems: 'center', gap: '6px' }}>
              <ShieldCheck size={14} /> Maharashtra Police RTI Black Spots (NH-52)
            </div>
            <div className="blackspot-count-badge" style={{ background: '#0284c7' }}>
              {rtiSites.length} Monitored Police Black Spot(s) Nearby
            </div>
            <div style={{ fontSize: '12px', color: '#cbd5e1', marginBottom: '8px', lineHeight: '1.4' }}>
              While predictive severity scoring is disabled on Indian corridors, official Maharashtra Police RTI records document high-fatality locations along this corridor (2023–2025):
            </div>
            <div className="blackspot-list" style={{ maxHeight: '180px', overflowY: 'auto' }}>
              {rtiSites.map((bs, idx) => (
                <div key={idx} className="blackspot-item" style={{ padding: '8px', fontSize: '12px', borderBottom: '1px solid #334155' }}>
                  <div style={{ fontWeight: '600', color: '#f8fafc' }}>
                    {bs.police_station} ({bs.district})
                  </div>
                  <div style={{ fontSize: '11px', color: '#94a3b8', marginTop: '2px' }}>
                    Fatalities (3-yr): <b>{bs.total_fatalities_3yr}</b> · Collisions: {bs.total_accidents_3yr} · Distance: {bs.distance_from_route_km} km
                  </div>
                  <div style={{ fontSize: '11px', color: '#38bdf8', marginTop: '2px' }}>
                    Trend: {bs.trend_classification}
                  </div>
                </div>
              ))}
            </div>
          </div>
        )}

        <div className="methodology-note" style={{ display: 'flex', alignItems: 'flex-start', gap: '6px' }}>
          <Info size={14} style={{ marginTop: '2px', flexShrink: 0 }} />
          <span><b>Scientific Integrity Rule:</b> RoadSafe strictly distinguishes empirical surveillance from predictive routing models. Held-out test models and spatial support surfaces are confined to verified Continental US demonstration networks.</span>
        </div>
      </div>
    );
  }

  // 2. SUPPORTED / PARTIAL ROUTE VIEW
  const metrics = routeData.metrics || {};
  const coverage = routeData.coverage || {};
  const covPct = (coverage.support_pct * 100).toFixed(1);
  const shapExp = metrics.shap_explanation || {};
  const factors = shapExp.factors || [];
  const alternatives = routeData.alternatives || [];
  const hotspotEvidence = routeData.evidence?.hotspot_cells || [];

  return (
    <div className="results-panel">
      {/* STATUS BADGE */}
      <div className="result-section">
        <div className="result-label">Route Domain Status</div>
        <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
          <span className={`risk-badge-large ${isSupported ? 'risk-low' : 'risk-medium'}`} style={{
            background: isSupported ? 'rgba(34, 197, 94, 0.2)' : 'rgba(234, 179, 8, 0.2)',
            color: isSupported ? '#4ade80' : '#facc15',
            borderColor: isSupported ? '#22c55e' : '#eab308'
          }}>
            {isSupported ? '✓ Fully Supported' : `⚠️ Partial Support (${covPct}%)`}
          </span>
        </div>
        <div style={{ fontSize: '11px', color: '#94a3b8', marginTop: '4px' }}>
          {routeData.distance_km} km route · {covPct}% within 15 km of empirical crash concentration cells
        </div>
      </div>

      {/* METRICS GRID */}
      <div className="stats-grid">
        <div className="stat-card">
          <div className="stat-card-num">
            {metrics.share_of_route_km_in_top_decile_cells != null
              ? `${(metrics.share_of_route_km_in_top_decile_cells * 100).toFixed(1)}%`
              : '0.0%'}
          </div>
          <div className="stat-card-label">In Top Decile Cells</div>
        </div>

        <div className="stat-card">
          <div className="stat-card-num">
            {metrics.max_calibrated_probability != null
              ? `${(metrics.max_calibrated_probability * 100).toFixed(2)}%`
              : '—'}
          </div>
          <div className="stat-card-label">Peak Calibrated Risk</div>
        </div>

        <div className="stat-card">
          <div className="stat-card-num">
            {formatOrdinal(metrics.max_cell_percentile)}
          </div>
          <div className="stat-card-label">Peak Concentration</div>
        </div>

        <div className="stat-card">
          <div className="stat-card-num">
            {formatOrdinal(metrics.distance_weighted_mean_percentile)}
          </div>
          <div className="stat-card-label">Weighted Percentile</div>
        </div>
      </div>

      {/* MODEL FLATNESS NOTICE (D7) */}
      {metrics.model_flatness_notice && (
        <div style={{
          background: 'rgba(15, 23, 42, 0.8)',
          border: '1px solid #38bdf8',
          borderRadius: '8px',
          padding: '10px 12px',
          marginTop: '12px',
          fontSize: '11px',
          color: '#cbd5e1',
          lineHeight: '1.4'
        }}>
          <div style={{ color: '#38bdf8', fontWeight: '700', marginBottom: '3px', display: 'flex', alignItems: 'center', gap: '5px' }}>
            <Info size={13} /> Model Physical Constraint Notice
          </div>
          {metrics.model_flatness_notice}
        </div>
      )}

      {/* RISK VS DISTANCE ELEVATION PROFILE CHART (D7) */}
      {metrics.risk_distance_profile && metrics.risk_distance_profile.length > 1 && (
        <div style={{
          background: '#1e293b',
          border: '1px solid #334155',
          borderRadius: '8px',
          padding: '12px',
          marginTop: '14px'
        }}>
          <div style={{ fontSize: '12px', fontWeight: '700', color: '#f8fafc', marginBottom: '4px', display: 'flex', alignItems: 'center', gap: '6px' }}>
            <TrendingUp size={14} color="#10b981" /> Risk Profile Along Corridor (Distance vs Risk)
          </div>
          <div style={{ fontSize: '10px', color: '#94a3b8', marginBottom: '8px' }}>
            Calibrated probability (%) and corridor concentration along route kilometers.
          </div>
          <div style={{ background: '#0f172a', borderRadius: '6px', padding: '6px', height: '90px' }}>
            <svg viewBox="0 0 280 80" style={{ width: '100%', height: '100%' }}>
              {/* Baseline */}
              <line x1="20" y1="65" x2="270" y2="65" stroke="#334155" />
              {/* Risk curve */}
              {(() => {
                const pts = metrics.risk_distance_profile;
                const maxD = pts[pts.length - 1].distance_km || 1;
                const maxP = Math.max(0.04, ...pts.map(p => p.impact_p_calibrated || 0));
                const poly = pts.map((p, idx) => {
                  const x = 20 + (p.distance_km / maxD) * 250;
                  const y = 65 - ((p.impact_p_calibrated || 0.02) / maxP) * 55;
                  return `${x.toFixed(1)},${y.toFixed(1)}`;
                }).join(' ');
                return (
                  <>
                    <polyline
                      fill="none"
                      stroke="#10b981"
                      strokeWidth="2"
                      points={poly}
                    />
                    {/* Markers for signals / junctions */}
                    {pts.filter(p => p.traffic_signal || p.junction).map((p, idx) => {
                      const x = 20 + (p.distance_km / maxD) * 250;
                      const y = 65 - ((p.impact_p_calibrated || 0.02) / maxP) * 55;
                      return (
                        <circle key={idx} cx={x} cy={y} r="3" fill="#ef4444" title={`km ${p.distance_km}: Signal/Junction`} />
                      );
                    })}
                  </>
                );
              })()}
              <text x="20" y="76" fill="#64748b" fontSize="8">0 km</text>
              <text x="250" y="76" fill="#64748b" fontSize="8">{routeData.distance_km} km</text>
            </svg>
          </div>
          <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '9px', color: '#94a3b8', marginTop: '4px' }}>
            <span>Green line: Calibrated Risk Probability</span>
            <span style={{ color: '#ef4444' }}>● OSM Signal / Intersection</span>
          </div>
        </div>
      )}

      {/* TIMING PROFILE PANEL */}
      {timingData && timingData.status === 'supported' && (
        <div className="safe-window-panel" style={{ marginTop: '16px' }}>
          <div className="result-label" style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
            <span>⏰ When crashes historically occur</span>
            <span style={{
              fontSize: '10px',
              padding: '2px 6px',
              borderRadius: '4px',
              background: timingData.confidence_level === 'High' ? '#166534' : '#854d0e',
              color: '#f8fafc'
            }}>
              {timingData.confidence_level} Confidence (N={timingData.sample_size_n?.toLocaleString()})
            </span>
          </div>

          {timingData.peak_window && (
            <div className="window-danger" style={{ marginTop: '8px' }}>
              ⚠️ Historical Peak Timing: <b>{timingData.peak_window.peak_window_label}</b>
              &nbsp;({(timingData.peak_window.peak_share * 100).toFixed(1)}% of corridor crashes)
            </div>
          )}

          <div className="hour-bars" style={{ marginTop: '10px' }}>
            {timingData.hourly_distribution?.map(h => (
              <div key={h.hour} className="hour-bar"
                style={{
                  height: `${Math.max(4, h.crash_share * 450)}px`,
                  backgroundColor: h.crash_share >= 0.06 ? '#ef4444' : h.crash_share >= 0.04 ? '#f59e0b' : '#10b981'
                }}
                title={`${h.label}: ${(h.crash_share * 100).toFixed(1)}% of historical crashes (${h.estimated_historical_crashes} collisions)`}
              />
            ))}
          </div>

          <div style={{ fontSize: '10px', color: '#94a3b8', marginTop: '6px', fontStyle: 'italic', lineHeight: '1.3' }}>
            {timingData.caveat}
          </div>
        </div>
      )}

      {/* SHAP EXPLANATION FACTORS */}
      {factors.length > 0 && (
        <div className="result-section" style={{ marginTop: '16px' }}>
          <div className="result-label">
            Feature Attribution (SHAP)
            <span style={{ fontSize: '10px', color: '#94a3b8', fontWeight: 'normal', marginLeft: '6px' }}>
              (association, not cause)
            </span>
          </div>
          <div style={{ fontSize: '11px', color: '#cbd5e1', marginBottom: '8px' }}>
            Base Probability: <b>50.0%</b> (Balanced Tree Prior) · Scale: <code>Probability Units</code>
          </div>
          <div style={{ display: 'flex', flexDirection: 'column', gap: '6px' }}>
            {factors.map((f, i) => (
              <div key={i} style={{
                background: 'rgba(30, 41, 59, 0.6)',
                padding: '8px 10px',
                borderRadius: '6px',
                borderLeft: `3px solid ${f.shap_value >= 0 ? '#ef4444' : '#10b981'}`,
                display: 'flex',
                justifyContent: 'space-between',
                alignItems: 'center',
                fontSize: '12px'
              }}>
                <div>
                  <span style={{ fontWeight: '600', color: '#f8fafc' }}>{f.feature}</span>
                  <span style={{ fontSize: '11px', color: '#94a3b8', marginLeft: '6px' }}>
                    ({f.direction})
                  </span>
                </div>
                <div style={{
                  fontFamily: 'monospace',
                  color: f.shap_value >= 0 ? '#f87171' : '#4ade80',
                  fontWeight: '600'
                }}>
                  {f.shap_value >= 0 ? `+${f.shap_value.toFixed(4)}` : f.shap_value.toFixed(4)}
                </div>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* ALTERNATIVE ROUTES */}
      {alternatives.length > 0 && (
        <div className="result-section" style={{ marginTop: '16px' }}>
          <div className="result-label">Available Driving Alternatives</div>
          {alternatives.map((alt, i) => (
            <div key={i} style={{
              background: 'rgba(30, 41, 59, 0.6)',
              padding: '8px 10px',
              borderRadius: '6px',
              marginBottom: '6px',
              fontSize: '12px'
            }}>
              <div style={{ display: 'flex', justifyContent: 'space-between', color: '#f8fafc', fontWeight: '600' }}>
                <span>Route Alternative {alt.alternative_index}</span>
                <span>{alt.distance_km} km</span>
              </div>
              <div style={{ fontSize: '11px', color: '#94a3b8', marginTop: '2px' }}>
                Mean Concentration: {alt.mean_cell_percentile != null ? `${alt.mean_cell_percentile}th` : '—'} ·
                Peak: {alt.max_cell_percentile != null ? `${alt.max_cell_percentile}th` : '—'}
              </div>
            </div>
          ))}
        </div>
      )}

      {/* NEARBY HOTSPOT CELLS EVIDENCE */}
      {hotspotEvidence.length > 0 && (
        <div className="result-section" style={{ marginTop: '16px' }}>
          <div className="result-label">Nearby Historical Concentration Cells</div>
          <div style={{ maxHeight: '140px', overflowY: 'auto' }}>
            {hotspotEvidence.slice(0, 5).map((c, i) => (
              <div key={i} style={{
                fontSize: '11px',
                padding: '4px 6px',
                borderBottom: '1px solid #334155',
                color: '#cbd5e1',
                display: 'flex',
                justifyContent: 'space-between'
              }}>
                <span>Cell {c.cell_id} ({c.level})</span>
                <span>{c.n_crashes} crashes · {formatOrdinal(c.concentration_percentile)} percentile ({c.distance_km} km)</span>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* SCIENTIFIC GOVERNANCE FOOTNOTE */}
      <div className="methodology-note" style={{ marginTop: '20px', display: 'flex', alignItems: 'flex-start', gap: '6px' }}>
        <Info size={14} style={{ marginTop: '2px', flexShrink: 0 }} />
        <span><b>Operational Semantics:</b> Binary traffic delay impact (Severity 4 vs 1-3) calibrated via Platt sigmoid scaling on 500,000 clean pre-crash records.
        Historical crash concentration reflects observed spatial clustering (2016–2023), unadjusted for exposure volume.</span>
      </div>
    </div>
  );
};

export default ResultsSidebar;
