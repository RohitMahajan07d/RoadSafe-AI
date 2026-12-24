import React, { useEffect, useState } from 'react';
import axios from 'axios';
import { Milestone, AlertCircle, ShieldCheck, Layers, Download } from 'lucide-react';
import AccountabilityPanel from './AccountabilityPanel';

const HotspotAnalyticsView = ({ onLocationClick }) => {
  const [subTab, setSubTab] = useState('chainage'); // 'chainage', 'rti', 'monitoring', 'us_kde'
  const [chainageData, setChainageData] = useState(null);
  const [investigationsData, setInvestigationsData] = useState(null);
  const [metaData, setMetaData] = useState(null);
  const [loading, setLoading] = useState(true);
  const [corridorFilter, setCorridorFilter] = useState('ALL');

  useEffect(() => {
    Promise.all([
      axios.get('/api/chainage/blackspots').catch(() => ({ data: null })),
      axios.get('/api/monitoring/investigations').catch(() => ({ data: null })),
      axios.get('/api/meta').catch(() => ({ data: null })),
    ]).then(([chRes, invRes, metaRes]) => {
      if (chRes?.data) setChainageData(chRes.data);
      if (invRes?.data) setInvestigationsData(invRes.data);
      if (metaRes?.data) setMetaData(metaRes.data);
      setLoading(false);
    }).catch(() => setLoading(false));
  }, []);

  const blackspots = chainageData?.blackspots || [];
  const filteredBlackspots = corridorFilter === 'ALL'
    ? blackspots
    : blackspots.filter(b => (b.corridor === corridorFilter || b.road === corridorFilter));

  const investigations = investigationsData?.investigations || [];

  return (
    <div style={{ padding: '24px', overflowY: 'auto', height: '100%', color: '#e2e8f0' }}>
      {/* HEADER */}
      <div style={{ marginBottom: '18px' }}>
        <h1 style={{ fontSize: '22px', fontWeight: '800', color: '#f8fafc', marginBottom: '6px' }}>
          Hotspot Analytics & Spatial Intelligence
        </h1>
        <p style={{ fontSize: '13px', color: '#94a3b8' }}>
          GIS spatial analysis spanning 1D highway chainage strip-maps, monitored RTI black spots, engineering decision support, and 2D KDE surfaces.
        </p>
      </div>

      {/* SUB-NAVIGATION TABS */}
      <div style={{ display: 'flex', gap: '8px', borderBottom: '1px solid #334155', paddingBottom: '8px', marginBottom: '20px' }}>
        <button
          onClick={() => setSubTab('chainage')}
          style={{
            display: 'inline-flex',
            alignItems: 'center',
            gap: '6px',
            padding: '8px 14px',
            background: subTab === 'chainage' ? '#0284c7' : '#1e293b',
            color: subTab === 'chainage' ? '#fff' : '#94a3b8',
            border: 'none',
            borderRadius: '6px',
            fontSize: '12px',
            fontWeight: '600',
            cursor: 'pointer'
          }}
        >
          <Milestone size={14} /> 1D Indian Chainage (NH-9 / NH-2)
        </button>

        <button
          onClick={() => setSubTab('monitoring')}
          style={{
            display: 'inline-flex',
            alignItems: 'center',
            gap: '6px',
            padding: '8px 14px',
            background: subTab === 'monitoring' ? '#0284c7' : '#1e293b',
            color: subTab === 'monitoring' ? '#fff' : '#94a3b8',
            border: 'none',
            borderRadius: '6px',
            fontSize: '12px',
            fontWeight: '600',
            cursor: 'pointer'
          }}
        >
          <AlertCircle size={14} /> Decision Support & Investigations
        </button>

        <button
          onClick={() => setSubTab('rti')}
          style={{
            display: 'inline-flex',
            alignItems: 'center',
            gap: '6px',
            padding: '8px 14px',
            background: subTab === 'rti' ? '#0284c7' : '#1e293b',
            color: subTab === 'rti' ? '#fff' : '#94a3b8',
            border: 'none',
            borderRadius: '6px',
            fontSize: '12px',
            fontWeight: '600',
            cursor: 'pointer'
          }}
        >
          <ShieldCheck size={14} /> RTI Black Spots (NH-52)
        </button>

        <button
          onClick={() => setSubTab('us_kde')}
          style={{
            display: 'inline-flex',
            alignItems: 'center',
            gap: '6px',
            padding: '8px 14px',
            background: subTab === 'us_kde' ? '#0284c7' : '#1e293b',
            color: subTab === 'us_kde' ? '#fff' : '#94a3b8',
            border: 'none',
            borderRadius: '6px',
            fontSize: '12px',
            fontWeight: '600',
            cursor: 'pointer'
          }}
        >
          <Layers size={14} /> US 2D Spatial KDE
        </button>
      </div>

      {/* TAB 1: 1D CHAINAGE STRIP-MAP */}
      {subTab === 'chainage' && (
        <div>
          <div style={{
            background: '#1e293b',
            border: '1px solid #334155',
            borderRadius: '8px',
            padding: '16px',
            marginBottom: '20px'
          }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '8px' }}>
              <div style={{ fontWeight: '700', fontSize: '15px', color: '#f8fafc' }}>
                1D Linear Chainage Hotspot Analysis (HK-PS-BAEL Microdata)
              </div>
              <span style={{ fontSize: '11px', background: '#0284c7', color: '#fff', padding: '3px 8px', borderRadius: '4px', fontWeight: 'bold' }}>
                Zero Fake Coordinates
              </span>
            </div>
            <p style={{ fontSize: '12px', color: '#94a3b8', lineHeight: '1.5', margin: '0 0 10px 0' }}>
              Indian highway concession microdata records crash locations exclusively by <b>linear chainage (kilometer markers)</b> along the roadway corridor. RoadSafe enforces strict GIS integrity: linear corridors are evaluated via 1D kernel density and segment aggregations, never interpolated into fabricated geographic coordinates.
            </p>

            <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(220px, 1fr))', gap: '10px', marginTop: '12px' }}>
              <div style={{ background: '#0f172a', padding: '10px', borderRadius: '6px', borderLeft: '3px solid #38bdf8' }}>
                <div style={{ fontSize: '11px', color: '#94a3b8' }}>NH-2 (Barwa-Panagarh) Persistence</div>
                <div style={{ fontSize: '16px', fontWeight: '700', color: '#38bdf8', marginTop: '2px' }}>
                  25.0% Capture
                </div>
                <div style={{ fontSize: '10px', color: '#64748b' }}>
                  Top 10% segments capture 25.0% of later crashes (vs 10.0% random baseline)
                </div>
              </div>

              <div style={{ background: '#0f172a', padding: '10px', borderRadius: '6px', borderLeft: '3px solid #f59e0b' }}>
                <div style={{ fontSize: '11px', color: '#94a3b8' }}>NH-9 (Pune-Solapur) Persistence</div>
                <div style={{ fontSize: '16px', fontWeight: '700', color: '#f59e0b', marginTop: '2px' }}>
                  15.3% Capture
                </div>
                <div style={{ fontSize: '10px', color: '#64748b' }}>
                  Top 10% segments capture 15.3% of later crashes (vs 10.0% random baseline)
                </div>
              </div>

              <div style={{ background: '#0f172a', padding: '10px', borderRadius: '6px', borderLeft: '3px solid #10b981' }}>
                <div style={{ fontSize: '11px', color: '#94a3b8' }}>MoRTH Black Spot Criteria</div>
                <div style={{ fontSize: '16px', fontWeight: '700', color: '#10b981', marginTop: '2px' }}>
                  ≥5 Severe / ≥10 Fatal
                </div>
                <div style={{ fontSize: '10px', color: '#64748b' }}>
                  Within 500m window across 3 consecutive years
                </div>
              </div>
            </div>
          </div>

          {/* CORRIDOR STRIP VISUALIZER */}
          <div style={{ background: '#1e293b', border: '1px solid #334155', borderRadius: '8px', padding: '16px', marginBottom: '20px' }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '14px' }}>
              <div style={{ fontWeight: '600', fontSize: '13px', color: '#f8fafc' }}>
                Corridor 500m Segments ({filteredBlackspots.length} Segments Identified)
              </div>
              <div style={{ display: 'flex', gap: '8px' }}>
                {['ALL', 'PS', 'BAEL'].map(c => (
                  <button
                    key={c}
                    onClick={() => setCorridorFilter(c)}
                    style={{
                      padding: '4px 8px',
                      background: corridorFilter === c ? '#0284c7' : '#0f172a',
                      color: corridorFilter === c ? '#fff' : '#94a3b8',
                      border: '1px solid #334155',
                      borderRadius: '4px',
                      fontSize: '11px',
                      cursor: 'pointer'
                    }}
                  >
                    {c === 'ALL' ? 'All Corridors' : c === 'PS' ? 'NH-9 (Pune-Solapur)' : 'NH-2 (Barwa-Adda)'}
                  </button>
                ))}
              </div>
            </div>

            {/* STRIP-MAP DISPLAY */}
            <div style={{ marginBottom: '16px', padding: '12px', background: '#0f172a', borderRadius: '6px', border: '1px solid #1e293b' }}>
              <div style={{ fontSize: '11px', color: '#94a3b8', marginBottom: '6px', display: 'flex', justifyContent: 'space-between' }}>
                <span>Corridor Start Chainage</span>
                <span>Corridor Linear Density Profile (500m aggregation)</span>
                <span>Corridor End Chainage</span>
              </div>
              <div style={{
                height: '42px',
                background: '#1e293b',
                borderRadius: '4px',
                position: 'relative',
                display: 'flex',
                alignItems: 'flex-end',
                padding: '4px',
                overflowX: 'auto',
                gap: '2px'
              }}>
                {filteredBlackspots.slice(0, 80).map((b, i) => {
                  const isBS = b.classification?.includes('Black Spot');
                  const kdeD = typeof b.kde_density === 'number' ? b.kde_density : (b.severe_accidents_all_years || 1);
                  const height = Math.min(36, Math.max(10, Math.round(kdeD * 3.5 + 8)));
                  const startK = b.chainage_start_km ?? b.segment_start_km ?? 0;
                  const endK = b.chainage_end_km ?? b.segment_end_km ?? 0;
                  const color = isBS ? '#ef4444' : kdeD > 3.0 ? '#f97316' : kdeD > 1.0 ? '#f59e0b' : '#38bdf8';
                  return (
                    <div
                      key={i}
                      title={`${b.corridor || b.road}: km ${startK.toFixed(2)}-${endK.toFixed(2)} | Density: ${kdeD.toFixed(2)} crashes/km | ${b.fatal_and_grievous_crashes ?? b.severe_accidents_all_years ?? 0} severe, ${b.total_fatalities ?? b.fatalities_all_years ?? 0} fatal`}
                      style={{
                        flex: '1 0 7px',
                        height: `${height}px`,
                        background: color,
                        borderRadius: '2px',
                        cursor: 'pointer',
                        transition: 'opacity 0.15s'
                      }}
                    />
                  );
                })}
              </div>
              <div style={{ display: 'flex', gap: '16px', fontSize: '11px', color: '#94a3b8', marginTop: '8px', flexWrap: 'wrap' }}>
                <span style={{ display: 'inline-flex', alignItems: 'center', gap: '6px' }}>
                  <span style={{ width: '10px', height: '10px', background: '#ef4444', borderRadius: '2px' }}></span>
                  High-severity segment (≥5 severe or ≥10 fatal in the record)
                </span>
                <span style={{ display: 'inline-flex', alignItems: 'center', gap: '6px' }}>
                  <span style={{ width: '10px', height: '10px', background: '#f97316', borderRadius: '2px' }}></span>
                  High 1D KDE Density (&gt;3.0 crashes/km)
                </span>
                <span style={{ display: 'inline-flex', alignItems: 'center', gap: '6px' }}>
                  <span style={{ width: '10px', height: '10px', background: '#f59e0b', borderRadius: '2px' }}></span>
                  Elevated Concentration (1.0–3.0 crashes/km)
                </span>
                <span style={{ display: 'inline-flex', alignItems: 'center', gap: '6px' }}>
                  <span style={{ width: '10px', height: '10px', background: '#38bdf8', borderRadius: '2px' }}></span>
                  Moderate Density (&lt;1.0 crashes/km)
                </span>
              </div>
            </div>

            {/* BLACKSPOTS TABLE */}
            <div style={{ overflowX: 'auto', maxHeight: '340px' }}>
              <table style={{ width: '100%', borderCollapse: 'collapse', fontSize: '12px', textAlign: 'left' }}>
                <thead>
                  <tr style={{ borderBottom: '1px solid #334155', color: '#94a3b8', fontSize: '10px', textTransform: 'uppercase' }}>
                    <th style={{ padding: '8px 10px' }}>Corridor</th>
                    <th style={{ padding: '8px 10px' }}>Chainage Segment</th>
                    <th style={{ padding: '8px 10px', textAlign: 'right' }}>1D KDE Density</th>
                    <th style={{ padding: '8px 10px', textAlign: 'right' }}>Severe Crashes</th>
                    <th style={{ padding: '8px 10px', textAlign: 'right' }}>Fatalities</th>
                    <th style={{ padding: '8px 10px', textAlign: 'center' }}>Classification</th>
                  </tr>
                </thead>
                <tbody>
                  {filteredBlackspots.slice(0, 50).map((b, i) => {
                    const startK = b.chainage_start_km ?? b.segment_start_km;
                    const endK = b.chainage_end_km ?? b.segment_end_km;
                    const startStr = typeof startK === 'number' ? startK.toFixed(2) : '0.00';
                    const endStr = typeof endK === 'number' ? endK.toFixed(2) : '0.00';
                    const severeCnt = b.fatal_and_grievous_crashes ?? b.severe_accidents_all_years ?? 0;
                    const fatalCnt = b.total_fatalities ?? b.fatalities_all_years ?? 0;
                    const kdeVal = typeof b.kde_density === 'number' ? b.kde_density.toFixed(2) : '0.00';
                    const isBS = b.classification?.includes('Black Spot');

                    return (
                      <tr key={i} style={{ borderBottom: '1px solid #334155', background: i % 2 === 0 ? 'rgba(15, 23, 42, 0.4)' : 'transparent' }}>
                        <td style={{ padding: '8px 10px', fontWeight: '600', color: '#f8fafc' }}>
                          {(b.corridor === 'PS' || b.road === 'PS') ? 'NH-9 (PSRDCL)' : 'NH-2 (BAEL)'}
                        </td>
                        <td style={{ padding: '8px 10px', fontFamily: 'monospace', color: '#cbd5e1' }}>
                          km {startStr} – {endStr}
                        </td>
                        <td style={{ padding: '8px 10px', textAlign: 'right', fontFamily: 'monospace', color: '#38bdf8', fontWeight: '600' }}>
                          {kdeVal} /km
                        </td>
                        <td style={{ padding: '8px 10px', textAlign: 'right', fontFamily: 'monospace', color: '#f87171' }}>
                          {severeCnt}
                        </td>
                        <td style={{ padding: '8px 10px', textAlign: 'right', fontFamily: 'monospace', color: '#ef4444', fontWeight: 'bold' }}>
                          {fatalCnt}
                        </td>
                        <td style={{ padding: '8px 10px', textAlign: 'center' }}>
                          <span style={{
                            padding: '2px 8px',
                            borderRadius: '12px',
                            fontSize: '10px',
                            fontWeight: 'bold',
                            background: isBS ? 'rgba(239, 68, 68, 0.2)' : 'rgba(245, 158, 11, 0.2)',
                            color: isBS ? '#ef4444' : '#f59e0b',
                            border: `1px solid ${isBS ? '#ef4444' : '#f59e0b'}`
                          }}>
                            {b.classification || (isBS ? 'High-severity segment (≥5 severe or ≥10 fatal in the record)' : 'High Density Cluster')}
                          </span>
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </div>
        </div>
      )}

      {/* TAB 2: DECISION SUPPORT & MONITORING INVESTIGATIONS */}
      {subTab === 'monitoring' && (
        <div>
          <div style={{
            background: '#1e293b',
            border: '1px solid #334155',
            borderRadius: '8px',
            padding: '16px',
            marginBottom: '20px'
          }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: '10px' }}>
              <div>
                <div style={{ fontWeight: '700', fontSize: '15px', color: '#f8fafc' }}>
                  Ranked Locations Needing Engineering Investigation (R4)
                </div>
                <div style={{ fontSize: '12px', color: '#94a3b8', marginTop: '2px' }}>
                  Prioritized by fatality count with exact Garwood 95% Poisson confidence intervals and prescriptive countermeasures.
                </div>
              </div>

              {/* CSV EXPORT BUTTON */}
              <a
                href="/api/monitoring/investigations?format=csv"
                download="roadsafe_investigations_report.csv"
                style={{
                  display: 'inline-flex',
                  alignItems: 'center',
                  gap: '6px',
                  background: 'linear-gradient(135deg, #0284c7, #0369a1)',
                  color: '#fff',
                  textDecoration: 'none',
                  padding: '8px 14px',
                  borderRadius: '6px',
                  fontSize: '12px',
                  fontWeight: '700',
                  boxShadow: '0 2px 8px rgba(0,0,0,0.3)'
                }}
              >
                <Download size={14} /> Download CSV Report
              </a>
            </div>

            {/* PRIORITY SUMMARY CARDS */}
            <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(140px, 1fr))', gap: '10px', marginTop: '14px' }}>
              <div style={{ background: '#0f172a', padding: '10px', borderRadius: '6px', borderLeft: '3px solid #ef4444' }}>
                <div style={{ fontSize: '10px', color: '#94a3b8' }}>Priority 1 (Critical)</div>
                <div style={{ fontSize: '18px', fontWeight: '800', color: '#ef4444', marginTop: '2px' }}>
                  {investigationsData?.priority_breakdown?.urgent ?? investigationsData?.priority_breakdown?.priority_1_critical ?? 0} Sites
                </div>
              </div>

              <div style={{ background: '#0f172a', padding: '10px', borderRadius: '6px', borderLeft: '3px solid #f59e0b' }}>
                <div style={{ fontSize: '10px', color: '#94a3b8' }}>Priority 2 (High)</div>
                <div style={{ fontSize: '18px', fontWeight: '800', color: '#f59e0b', marginTop: '2px' }}>
                  {investigationsData?.priority_breakdown?.high ?? investigationsData?.priority_breakdown?.priority_2_high ?? 0} Sites
                </div>
              </div>

              <div style={{ background: '#0f172a', padding: '10px', borderRadius: '6px', borderLeft: '3px solid #10b981' }}>
                <div style={{ fontSize: '10px', color: '#94a3b8' }}>Priority 3 (Monitoring)</div>
                <div style={{ fontSize: '18px', fontWeight: '800', color: '#10b981', marginTop: '2px' }}>
                  {investigationsData?.priority_breakdown?.monitoring ?? investigationsData?.priority_breakdown?.priority_3_monitoring ?? 0} Sites
                </div>
              </div>
            </div>
          </div>

          {/* INVESTIGATIONS TABLE */}
          <div style={{ background: '#1e293b', border: '1px solid #334155', borderRadius: '8px', padding: '16px' }}>
            <div style={{ fontSize: '11px', color: '#94a3b8', marginBottom: '12px', background: 'rgba(15, 23, 42, 0.6)', padding: '8px 12px', borderRadius: '6px', borderLeft: '3px solid #38bdf8' }}>
              <b>Explicit Ranking Rule:</b> {investigationsData?.ranking_rule || '1. Priority Tier (Critical if 3-yr fatalities >= 10, persistent elevation, or detectable trend increase; High if fatalities >= 5 or crashes >= 10; Monitoring otherwise); 2. 3-Year Fatalities descending; 3. 3-Year Crashes descending.'}
            </div>

            <div style={{ overflowX: 'auto', maxHeight: '420px' }}>
              <table style={{ width: '100%', borderCollapse: 'collapse', fontSize: '12px', textAlign: 'left' }}>
                <thead>
                  <tr style={{ borderBottom: '1px solid #334155', color: '#94a3b8', fontSize: '10px', textTransform: 'uppercase' }}>
                    <th style={{ padding: '8px 10px' }}>Rank</th>
                    <th style={{ padding: '8px 10px' }}>Location / Police Station</th>
                    <th style={{ padding: '8px 10px' }}>District</th>
                    <th style={{ padding: '8px 10px', textAlign: 'right' }}>3-Yr Fatalities</th>
                    <th style={{ padding: '8px 10px', textAlign: 'center' }}>Garwood 95% CI</th>
                    <th style={{ padding: '8px 10px', textAlign: 'center' }}>Priority</th>
                    <th style={{ padding: '8px 10px' }}>Recommended Engineering Action</th>
                  </tr>
                </thead>
                <tbody>
                  {investigations.map((inv, idx) => {
                    const isUrgent = inv.priority?.includes('Critical') || inv.priority === 'Urgent';
                    const isHigh = inv.priority?.includes('High') || inv.priority === 'High';
                    const badgeColor = isUrgent ? '#ef4444' : isHigh ? '#f59e0b' : '#38bdf8';
                    const psName = inv.police_station || inv.location_name || `Site #${inv.site_id}`;
                    const distName = inv.district || 'Maharashtra';
                    const ciStr = inv.garwood_poisson_ci_95 && inv.garwood_poisson_ci_95.length === 2
                      ? `[${inv.garwood_poisson_ci_95[0]}–${inv.garwood_poisson_ci_95[1]}]`
                      : inv.poisson_95_ci || 'N/A';

                    return (
                      <tr key={idx} style={{ borderBottom: '1px solid #334155', background: idx % 2 === 0 ? 'rgba(15, 23, 42, 0.4)' : 'transparent' }}>
                        <td style={{ padding: '8px 10px', fontFamily: 'monospace', fontWeight: '700', color: '#f8fafc' }}>
                          #{inv.rank}
                        </td>
                        <td style={{ padding: '8px 10px', fontWeight: '600', color: '#f8fafc' }}>
                          {psName}
                        </td>
                        <td style={{ padding: '8px 10px', color: '#94a3b8' }}>
                          {distName}
                        </td>
                        <td style={{ padding: '8px 10px', textAlign: 'right', fontFamily: 'monospace', color: '#f87171', fontWeight: 'bold' }}>
                          {inv.fatalities_3yr}
                        </td>
                        <td style={{ padding: '8px 10px', textAlign: 'center', fontFamily: 'monospace', color: '#cbd5e1', fontSize: '11px' }}>
                          {ciStr}
                        </td>
                        <td style={{ padding: '8px 10px', textAlign: 'center' }}>
                          <span style={{
                            padding: '2px 8px',
                            borderRadius: '10px',
                            fontSize: '10px',
                            fontWeight: 'bold',
                            background: `${badgeColor}22`,
                            color: badgeColor,
                            border: `1px solid ${badgeColor}`
                          }}>
                            {inv.priority}
                          </span>
                        </td>
                        <td style={{ padding: '8px 10px', color: '#cbd5e1', fontSize: '11px' }}>
                          {inv.recommended_action}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </div>
        </div>
      )}

      {/* TAB 3: RTI BLACK SPOTS */}
      {subTab === 'rti' && (
        <AccountabilityPanel onLocationClick={onLocationClick} />
      )}

      {/* TAB 4: US 2D SPATIAL KDE */}
      {subTab === 'us_kde' && (
        <div style={{ background: '#1e293b', border: '1px solid #334155', borderRadius: '8px', padding: '16px' }}>
          <h2 style={{ fontSize: '16px', fontWeight: '700', color: '#f8fafc', marginBottom: '8px' }}>
            US Continental 2D Kernel Density Estimation (KDE) Surface & Concentration Grid
          </h2>
          <p style={{ fontSize: '12px', color: '#94a3b8', lineHeight: '1.5', marginBottom: '14px' }}>
            GIS spatial analysis evaluating genuine continuous crash density via haversine Gaussian kernel smoothing, cross-validated spatial-block log-likelihood, and historical crash concentration percentiles.
          </p>

          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(220px, 1fr))', gap: '12px', marginBottom: '16px' }}>
            <div style={{ background: '#0f172a', padding: '12px', borderRadius: '6px' }}>
              <div style={{ fontSize: '11px', color: '#94a3b8' }}>Continuous KDE Active Cells</div>
              <div style={{ fontSize: '20px', fontWeight: '800', color: '#10b981', marginTop: '2px' }}>
                {metaData?.database_statistics?.kde_spatial_density_cells ? metaData.database_statistics.kde_spatial_density_cells.toLocaleString() : '11,894'} Cells
              </div>
              <div style={{ fontSize: '10px', color: '#64748b' }}>crashes / km² density units (5.0 km hotspot layer)</div>
            </div>

            <div style={{ background: '#0f172a', padding: '12px', borderRadius: '6px' }}>
              <div style={{ fontSize: '11px', color: '#94a3b8' }}>Concentration Count Grid</div>
              <div style={{ fontSize: '20px', fontWeight: '800', color: '#38bdf8', marginTop: '2px' }}>11,894 Cells</div>
              <div style={{ fontSize: '10px', color: '#64748b' }}>0.1° bins with n ≥ 30 crashes</div>
            </div>

            <div style={{ background: '#0f172a', padding: '12px', borderRadius: '6px' }}>
              <div style={{ fontSize: '11px', color: '#94a3b8' }}>Bandwidth Justification</div>
              <div style={{ fontSize: '16px', fontWeight: '700', color: '#f59e0b', marginTop: '4px' }}>5.0 km Hotspot / 350.0 km Regional</div>
              <div style={{ fontSize: '10px', color: '#64748b' }}>Spatial-block log-likelihood: 350 km macro plateau (+1.1246), 5 km cluster resolution</div>
            </div>

            <div style={{ background: '#0f172a', padding: '12px', borderRadius: '6px' }}>
              <div style={{ fontSize: '11px', color: '#94a3b8' }}>Spatial Evaluation Metric</div>
              <div style={{ fontSize: '16px', fontWeight: '700', color: '#a855f7', marginTop: '4px' }}>Haversine Great-Circle</div>
              <div style={{ fontSize: '10px', color: '#64748b' }}>BallTree spherical distance (km)</div>
            </div>
          </div>

          {/* DENSITY UNITS LEGEND */}
          <div style={{ background: '#0f172a', border: '1px solid #334155', borderRadius: '6px', padding: '14px', marginBottom: '16px' }}>
            <div style={{ fontSize: '12px', fontWeight: '700', color: '#f8fafc', marginBottom: '8px' }}>
              Continuous Density Legend (crashes per km², 5.0 km Gaussian Haversine KDE)
            </div>
            <div style={{ display: 'flex', alignItems: 'center', gap: '8px', flexWrap: 'wrap' }}>
              <div style={{ display: 'flex', alignItems: 'center', gap: '6px' }}>
                <span style={{ width: '14px', height: '14px', borderRadius: '3px', background: '#475569' }}></span>
                <span style={{ fontSize: '11px', color: '#cbd5e1' }}>&lt; 0.08 (Below p50: Baseline)</span>
              </div>
              <div style={{ display: 'flex', alignItems: 'center', gap: '6px' }}>
                <span style={{ width: '14px', height: '14px', borderRadius: '3px', background: '#f59e0b' }}></span>
                <span style={{ fontSize: '11px', color: '#cbd5e1' }}>0.08 – 0.24 (p50–p75: Moderate)</span>
              </div>
              <div style={{ display: 'flex', alignItems: 'center', gap: '6px' }}>
                <span style={{ width: '14px', height: '14px', borderRadius: '3px', background: '#f97316' }}></span>
                <span style={{ fontSize: '11px', color: '#cbd5e1' }}>0.24 – 0.88 (p75–p90: Elevated)</span>
              </div>
              <div style={{ display: 'flex', alignItems: 'center', gap: '6px' }}>
                <span style={{ width: '14px', height: '14px', borderRadius: '3px', background: '#ef4444' }}></span>
                <span style={{ fontSize: '11px', color: '#cbd5e1' }}>0.88 – 2.81 (p90–p97: High Density)</span>
              </div>
              <div style={{ display: 'flex', alignItems: 'center', gap: '6px' }}>
                <span style={{ width: '14px', height: '14px', borderRadius: '3px', background: '#991b1b' }}></span>
                <span style={{ fontSize: '11px', color: '#cbd5e1' }}>≥ 2.81 (p97+: Extreme Hotspot)</span>
              </div>
            </div>
          </div>

          <div style={{ fontSize: '12px', color: '#cbd5e1', lineHeight: '1.6', background: 'rgba(15, 23, 42, 0.5)', padding: '12px', borderRadius: '6px' }}>
            <b>Dual-Scale KDE Protocol:</b> Hotspot detection uses a 5.0 km Gaussian Haversine kernel fitted across 500,000 geolocated crashes and evaluated at observed crash cell centroids (11,894 cells) to resolve local roadway clusters without oversmoothing. Macro regional context uses 350.0 km smoothing (+1.1246 CV log-likelihood plateau) masked to land within 30 km of observed crashes.
          </div>
        </div>
      )}
    </div>
  );
};

export default HotspotAnalyticsView;

