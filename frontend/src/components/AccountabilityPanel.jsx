import React, { useEffect, useState } from 'react';
import axios from 'axios';
import { FileText, AlertTriangle } from 'lucide-react';
import './AccountabilityPanel.css';

const AccountabilityPanel = ({ onLocationClick }) => {
  const [data, setData] = useState(null);
  const [loading, setLoading] = useState(true);
  const [sortField, setSortField] = useState('trend');

  useEffect(() => {
    axios.get('/api/india/blackspot-trends')
      .then(res => {
        setData(res.data);
        setLoading(false);
      })
      .catch(err => {
        console.error('Error fetching accountability data:', err);
        setLoading(false);
      });
  }, []);

  if (loading) return <div className="accountability-loading">Loading RTI data...</div>;
  if (!data || !data.summary) return <div className="accountability-error">Error loading data.</div>;

  const { summary, geojson } = data;
  const trendCounts = summary.trend_counts || {};

  // Sort features
  const sortedFeatures = [...(geojson?.features || [])].sort((a, b) => {
    const propsA = a.properties || {};
    const propsB = b.properties || {};

    const getRank = (p) => {
      if (p.persistently_elevated) return 1;
      if (p.fatalities_trend_label === 'Detectable increase') return 2;
      if (p.fatalities_trend_label === 'No detectable change') return 3;
      if (p.fatalities_trend_label === 'Detectable decrease') return 4;
      if (p.fatalities_trend_label === 'Too few events') return 5;
      return 6;
    };

    return getRank(propsA) - getRank(propsB);
  });

  return (
    <div className="accountability-panel">
      <div style={{ marginBottom: '16px' }}>
        <h2 style={{ fontFamily: 'var(--font-heading)', fontSize: '18px', color: 'var(--text-primary)', marginBottom: '4px' }}>
          Black Spot Accountability
        </h2>
        <div style={{ fontSize: '12px', color: 'var(--text-muted)' }}>
          Tracking whether known danger zones are improving or worsening, using official Maharashtra Police RTI data (2023–2025) and exact multinomial tests (Benjamini-Hochberg FDR q=0.10).
        </div>
      </div>

      <div className="citation-banner">
        <div className="citation-title" style={{ display: 'flex', alignItems: 'center', gap: '6px' }}>
          <FileText size={14} /> Data Source: Maharashtra Police Highway RTI Disclosure
        </div>
        <div className="citation-text">
          NH-52 Monitored Black Spots across Dhule, Chhatrapati Sambhajinagar, Jalna, Beed, and Dharashiv.
        </div>
        <div className="citation-subtext">
          Provisional observation baseline. Regression to the mean operates across high-crash locations; evaluation uses exact conditional multinomial testing.
        </div>
      </div>

      <div className="summary-cards">
        <div className="summary-card worsening">
          <div className="card-num">{trendCounts.detectable_increase ?? 0}</div>
          <div className="card-label">Detectable Increase</div>
        </div>
        <div className="summary-card improving">
          <div className="card-num">{trendCounts.detectable_decrease ?? 0}</div>
          <div className="card-label">Detectable Decrease</div>
        </div>
        <div className="summary-card persistent">
          <div className="card-num">{summary.persistently_elevated_count ?? 0}</div>
          <div className="card-label">Persistently Elevated</div>
        </div>
        <div className="summary-card stable">
          <div className="card-num">{trendCounts.no_detectable_change ?? 0}</div>
          <div className="card-label">No Detectable Change</div>
        </div>
      </div>

      <div className="methodology-note">
        {summary.methodology_note || "Exact conditional multinomial trend testing (Benjamini-Hochberg FDR q=0.10) per monitored black spot on NH-52, Maharashtra."}
      </div>

      <div className="locations-table-container">
        <table className="locations-table">
          <thead>
            <tr>
              <th>District / Station</th>
              <th>Fatalities (23→24→25)</th>
              <th onClick={() => setSortField('trend')} className="sortable-header">Trend (FDR q=0.10) ↕</th>
            </tr>
          </thead>
          <tbody>
            {sortedFeatures.map((f, i) => {
              const p = f.properties || {};
              const label = p.fatalities_trend_label || p.trend_classification || 'No detectable change';
              const isIncrease = label.toLowerCase().includes('increase');
              const isDecrease = label.toLowerCase().includes('decrease');
              const badgeClass = isIncrease ? 'worsening' : isDecrease ? 'improving' : 'stable';

              return (
                <tr key={i} onClick={() => onLocationClick && onLocationClick(f.geometry.coordinates)}>
                  <td>
                    <div className="loc-district">{p.district}</div>
                    <div className="loc-ps">{p.police_station}</div>
                  </td>
                  <td>
                    <div className="fatality-nums">
                      {p.fatalities_2023 ?? 0} <span className="arrow">→</span> {p.fatalities_2024 ?? 0} <span className="arrow">→</span> {p.fatalities_2025 ?? 0}
                    </div>
                  </td>
                  <td>
                    <div style={{ display: 'flex', flexDirection: 'column', gap: '4px', alignItems: 'flex-start' }}>
                      <span className={`trend-badge ${badgeClass}`}>
                        {label}
                      </span>
                      {p.persistently_elevated && (
                        <span className="trend-badge persistent" style={{ fontSize: '9px', padding: '2px 6px', display: 'inline-flex', alignItems: 'center', gap: '3px' }}>
                          <AlertTriangle size={10} /> Persistently Elevated
                        </span>
                      )}
                    </div>
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    </div>
  );
};

export default AccountabilityPanel;
