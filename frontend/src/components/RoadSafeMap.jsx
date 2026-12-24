import React, { useEffect, useState } from 'react';
import { MapContainer, TileLayer, CircleMarker, Popup, GeoJSON, Marker, Pane, useMap, useMapEvents } from 'react-leaflet';
import 'leaflet/dist/leaflet.css';
import axios from 'axios';
import L from 'leaflet';

// Fix for default leaflet icons not showing
delete L.Icon.Default.prototype._getIconUrl;
L.Icon.Default.mergeOptions({
  iconRetinaUrl: 'https://unpkg.com/leaflet@1.9.4/dist/images/marker-icon-2x.png',
  iconUrl: 'https://unpkg.com/leaflet@1.9.4/dist/images/marker-icon.png',
  shadowUrl: 'https://unpkg.com/leaflet@1.9.4/dist/images/marker-shadow.png',
});

// Custom icon for top risk waypoints
const warningIcon = new L.Icon({
  iconUrl: 'https://raw.githubusercontent.com/pointhi/leaflet-color-markers/master/img/marker-icon-red.png',
  shadowUrl: 'https://cdnjs.cloudflare.com/ajax/libs/leaflet/0.7.7/images/marker-shadow.png',
  iconSize: [25, 41],
  iconAnchor: [12, 41],
  popupAnchor: [1, -34],
  shadowSize: [41, 41]
});

const blackSpotIcon = (classification) => L.divIcon({
  className: 'blackspot-marker',
  html: `<div style="
    width: 0; height: 0;
    border-left: 7px solid transparent;
    border-right: 7px solid transparent;
    border-bottom: 12px solid ${classification?.includes('severe') || classification?.includes('Black Spot') ? '#FF0000' : '#FFA500'};
    filter: drop-shadow(0 0 2px rgba(0,0,0,0.6));
  "></div>`,
  iconSize: [14, 12],
  iconAnchor: [7, 12]
});

const trendIcon = (trend, persistent) => {
  if (persistent) {
    return L.divIcon({
      className: 'trend-marker persistent',
      html: `<div style="width: 14px; height: 14px; background: #8b0000; border-radius: 50%; border: 2px solid #fff; display: flex; align-items: center; justify-content: center; color: white; font-weight: bold; font-size: 10px;">!</div>`,
      iconSize: [14, 14], iconAnchor: [7, 7]
    });
  }
  if (trend?.startsWith('Worsening') || trend === 'Detectable increase') {
    return L.divIcon({
      className: 'trend-marker worsening',
      html: `<div style="width: 0; height: 0; border-left: 6px solid transparent; border-right: 6px solid transparent; border-bottom: 12px solid #e53e3e;"></div>`,
      iconSize: [12, 12], iconAnchor: [6, 12]
    });
  }
  if (trend?.startsWith('Improving') || trend === 'Detectable decrease') {
    return L.divIcon({
      className: 'trend-marker improving',
      html: `<div style="width: 0; height: 0; border-left: 6px solid transparent; border-right: 6px solid transparent; border-top: 12px solid #48bb78;"></div>`,
      iconSize: [12, 12], iconAnchor: [6, 0]
    });
  }
  return L.divIcon({
    className: 'trend-marker neutral',
    html: `<div style="width: 10px; height: 10px; background: ${trend === 'Volatile' ? '#ed8936' : '#a0aec0'}; border-radius: 50%; border: 1px solid #fff;"></div>`,
    iconSize: [10, 10], iconAnchor: [5, 5]
  });
};

const getRadiusByZoom = (zoom) => {
  if (zoom <= 4) return 2;
  if (zoom <= 6) return 3;
  if (zoom <= 8) return 5;
  return 8;
};

const MapUpdater = ({ routeData }) => {
  const map = useMap();
  useEffect(() => {
    if (routeData && routeData.route && routeData.route.features && routeData.route.features.length > 0) {
      const allCoords = routeData.route.features.flatMap(f => f.geometry.coordinates);
      if (allCoords.length > 0) {
        const lats = allCoords.map(c => c[1]);
        const lngs = allCoords.map(c => c[0]);
        const bounds = [
          [Math.min(...lats), Math.min(...lngs)],
          [Math.max(...lats), Math.max(...lngs)]
        ];
        map.fitBounds(bounds, { padding: [50, 50] });
      }
    }
  }, [routeData, map]);

  useEffect(() => {
    const handleFlyTo = (e) => {
      const { lat, lng } = e.detail;
      map.flyTo([lat, lng], 14, { duration: 1.5 });
    };
    window.addEventListener('flyToLocation', handleFlyTo);
    return () => window.removeEventListener('flyToLocation', handleFlyTo);
  }, [map]);

  return null;
};

const ZoomTracker = ({ onZoomChange }) => {
  const map = useMap();
  useMapEvents({
    zoomend: () => onZoomChange(map.getZoom())
  });
  return null;
};

const RoadSafeMap = ({ routeData }) => {
  const [hotspotsKde, setHotspotsKde] = useState(null);
  const [regionalKdeGrid, setRegionalKdeGrid] = useState(null);
  const [showRegionalContext, setShowRegionalContext] = useState(false);
  const [accountabilityTrends, setAccountabilityTrends] = useState(null);
  const [currentZoom, setCurrentZoom] = useState(4);

  useEffect(() => {
    const fetchData = async () => {
      try {
        const [kdeRes, trendsRes] = await Promise.all([
          axios.get('/api/hotspots/kde').catch(() => ({ data: null })),
          axios.get('/api/india/blackspot-trends').catch(() => ({ data: null }))
        ]);
        if (kdeRes.data) {
          // Sort ascending so hot cells are drawn on top (F1)
          const data = kdeRes.data;
          if (data.features) {
            data.features.sort((a, b) =>
              (a.properties?.density_crashes_per_km2 || 0) - (b.properties?.density_crashes_per_km2 || 0)
            );
          }
          setHotspotsKde(data);
        }
        if (trendsRes.data && trendsRes.data.geojson) setAccountabilityTrends(trendsRes.data.geojson);
      } catch (e) {
        console.error("Failed to load map data", e);
      }
    };
    fetchData();
  }, []);

  // Lazy fetch masked 350 km regional surface when toggled on (F2)
  useEffect(() => {
    if (showRegionalContext && !regionalKdeGrid) {
      axios.get('/api/hotspots/kde-regional')
        .then(res => {
          if (res.data) {
            const data = res.data;
            if (data.features) {
              data.features.sort((a, b) =>
                (a.properties?.density_crashes_per_1000km2 || 0) - (b.properties?.density_crashes_per_1000km2 || 0)
              );
            }
            setRegionalKdeGrid(data);
          }
        })
        .catch(err => console.error("Failed to load regional KDE", err));
    }
  }, [showRegionalContext, regionalKdeGrid]);

  const getRouteStyle = (feature) => {
    if (feature?.properties?.risk_color) {
      return { color: feature.properties.risk_color, weight: 6, opacity: 1.0, lineCap: 'round', lineJoin: 'round' };
    }
    if (routeData?.status === 'supported') return { color: '#22c55e', weight: 6, opacity: 1.0, lineCap: 'round', lineJoin: 'round' };
    if (routeData?.status === 'partial') return { color: '#eab308', weight: 6, opacity: 1.0, lineCap: 'round', lineJoin: 'round' };
    return { color: '#64748b', weight: 5, dashArray: '6,6', opacity: 0.9 };
  };

  const isIndiaMode = routeData && (routeData.region === 'india' || routeData.evidence?.rti_sites_within_2km?.length > 0);

  return (
    <div style={{
      position:'relative', height:'100%', width:'100%',
      borderTop: isIndiaMode ? '3px solid #FF9933' : '3px solid var(--accent)'
    }}>
      <div style={{
        position: 'absolute', top: '12px', left: '55px', zIndex: 1000,
        background: 'var(--bg-raised)', border: '1px solid var(--border-default)',
        padding: '6px 12px', borderRadius: 'var(--radius-md)',
        fontSize: '12px', fontWeight: 'bold', color: 'var(--text-primary)',
        boxShadow: '0 2px 6px rgba(0,0,0,0.3)', pointerEvents: 'none'
      }}>
        {isIndiaMode ? 'India Surveillance Mode' : 'Methodology Benchmark Mode (2D Haversine KDE)'}
      </div>

      <MapContainer
        center={[39.5, -98.35]} zoom={4}
        preferCanvas={true}
        style={{ height: '100%', width: '100%' }}
      >
        <ZoomTracker onZoomChange={setCurrentZoom} />
        <TileLayer
          url="https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png"
          attribution='&copy; OpenStreetMap contributors'
        />

        {/* F2: Optional Masked 350 km Regional Density Context (Canvas, within 30km of crashes) */}
        {showRegionalContext && regionalKdeGrid && regionalKdeGrid.features && regionalKdeGrid.features.map((f, idx) => {
          const [lng, lat] = f.geometry.coordinates;
          const d = f.properties.density_crashes_per_1000km2 || 0;
          let color = '#38bdf8';
          if (d >= 50.0) color = '#dc2626';
          else if (d >= 20.0) color = '#ea580c';
          else if (d >= 5.0) color = '#f59e0b';

          return (
            <CircleMarker
              key={`reg-${idx}`}
              center={[lat, lng]}
              pathOptions={{ color, fillColor: color, fillOpacity: 0.35, stroke: false }}
              radius={currentZoom <= 4 ? 3 : 5}
            >
              <Popup>
                <div style={{ minWidth: '160px', fontSize: '12px' }}>
                  <div style={{ fontWeight: 'bold', color, marginBottom: '4px' }}>
                    Regional Density Context (350 km Smoothing)
                  </div>
                  <div><b>{d.toFixed(1)}</b> crashes / 1,000 km²</div>
                  <div style={{ fontSize: '10px', color: '#94a3b8', marginTop: '4px' }}>
                    Regional context surface (masked to CONUS within 30 km of crashes)
                  </div>
                </div>
              </Popup>
            </CircleMarker>
          );
        })}

        {/* F1: Default Hotspot-scale KDE (5 km) on Observed Hotspot Cells */}
        {hotspotsKde && hotspotsKde.features && hotspotsKde.features.map((f, idx) => {
          const [lng, lat] = f.geometry.coordinates;
          const p = f.properties;
          const d = p.density_crashes_per_km2 || 0;
          const color = p.color || (
            d >= 2.81 ? '#b91c1c' :
            d >= 0.88 ? '#ef4444' :
            d >= 0.24 ? '#f97316' :
            d >= 0.08 ? '#f59e0b' : '#94a3b8'
          );
          const opacity = p.opacity || (
            d >= 2.81 ? 0.95 :
            d >= 0.88 ? 0.85 :
            d >= 0.24 ? 0.70 :
            d >= 0.08 ? 0.55 : 0.25
          );
          const radius = getRadiusByZoom(currentZoom);

          return (
            <CircleMarker
              key={`hs-kde-${idx}`}
              center={[lat, lng]}
              pathOptions={{ color, fillColor: color, fillOpacity: opacity, stroke: false }}
              radius={radius}
            >
              <Popup>
                <div style={{ minWidth: '160px', fontSize: '12px', lineHeight: '1.5' }}>
                  <div style={{ fontWeight: 'bold', color, marginBottom: '4px', fontSize: '13px' }}>
                    Hotspot-scale KDE (5 km)
                  </div>
                  <div><b>Density:</b> {d.toFixed(2)} crashes / km²</div>
                  <div><b>Observed Crashes:</b> {p.n_crashes}</div>
                  <div style={{ fontSize: '11px', color: '#94a3b8', marginTop: '4px' }}>
                    Bandwidth: 5.0 km (Haversine Gaussian)
                  </div>
                </div>
              </Popup>
            </CircleMarker>
          );
        })}

        {/* F3: Route Layer with Thicker Polyline & White Casing in Dedicated High-Z-Index Pane */}
        {routeData && routeData.route && (
          <Pane name="routePane" style={{ zIndex: 650 }}>
            {/* White casing underneath */}
            <GeoJSON
              key={`casing-${routeData.distance_km}-${routeData.status || ''}-${routeData.route.features?.length || 0}`}
              data={routeData.route}
              style={() => ({
                color: '#ffffff',
                weight: 10,
                opacity: 0.95,
                lineCap: 'round',
                lineJoin: 'round'
              })}
            />
            {/* Colored route line on top */}
            <GeoJSON
              key={`route-${routeData.distance_km}-${routeData.status || ''}-${routeData.route.features?.length || 0}`}
              data={routeData.route}
              style={getRouteStyle}
            />
          </Pane>
        )}

        {/* Accountability Trends */}
        {accountabilityTrends && accountabilityTrends.features && accountabilityTrends.features.map((f, idx) => {
          const p = f.properties;
          const [lng, lat] = f.geometry.coordinates;
          const trend = p.trend_classification;
          return (
            <Marker key={`trend-${idx}`} position={[lat, lng]} icon={trendIcon(trend, p.persistent_high_risk)}>
              <Popup>
                <div style={{minWidth:'200px', fontSize:'13px'}}>
                  <div style={{fontWeight:'bold', color: '#4299e1', marginBottom:'4px'}}>
                    Trend: {trend}
                  </div>
                  {p.persistent_high_risk && (
                    <div style={{fontWeight:'bold', color: '#e53e3e', fontSize: '11px', marginBottom:'4px'}}>
                      Persistent High-Risk
                    </div>
                  )}
                  <div style={{fontSize:'12px', color:'#718096', marginBottom:'8px'}}>
                    {p.district} ({p.police_station})
                  </div>
                  <div>
                    <b>2023:</b> {p.fatalities_2023} fatalities <br/>
                    <span style={{color:'#718096'}}>↓</span><br/>
                    <b>2024:</b> {p.fatalities_2024} fatalities <br/>
                    <span style={{color:'#718096'}}>↓</span><br/>
                    <b>2025:</b> {p.fatalities_2025} fatalities
                  </div>
                </div>
              </Popup>
            </Marker>
          );
        })}

        <MapUpdater routeData={routeData} />
      </MapContainer>

      {/* ROUTE DOMAIN OVERLAY */}
      {routeData && (
        <div className="map-risk-badge">
          <div className="map-risk-dot"
            style={{
              backgroundColor: routeData.status === 'supported' ? '#22c55e'
                : routeData.status === 'partial' ? '#eab308' : '#94a3b8'
            }}
          />
          <span className="map-risk-label">
            {routeData.status === 'supported' ? 'Fully Supported Route'
              : routeData.status === 'partial' ? 'Partially Supported Route'
              : 'Out of Domain'}
          </span>
          <span className="map-risk-detail">
            {routeData.distance_km} km
            {routeData.coverage ? ` · ${(routeData.coverage.support_pct * 100).toFixed(0)}% support` : ''}
          </span>
        </div>
      )}

      {/* F4: 2D SPATIAL KDE & RISK LEGEND */}
      <div className="map-legend">
        <div className="legend-title">2D Spatial KDE (5 km Hotspots)</div>
        {[
          { color: '#b91c1c', label: 'Severe (>2.81 / km², p97+)' },
          { color: '#ef4444', label: 'High (0.88–2.81 / km², p90–p97)' },
          { color: '#f97316', label: 'Elevated (0.24–0.88 / km², p75–p90)' },
          { color: '#f59e0b', label: 'Moderate (0.08–0.24 / km², p50–p75)' },
          { color: '#94a3b8', label: 'Lowest (<0.08 / km², <p50)' },
        ].map(item => (
          <div className="legend-item" key={item.label}>
            <div className="legend-dot" style={{ backgroundColor: item.color }} />
            {item.label}
          </div>
        ))}
        <div className="legend-divider" />
        <div style={{ fontSize: '10px', color: '#94a3b8', marginBottom: '8px' }}>
          Hotspot-scale KDE (5 km) · 11,894 cells
        </div>

        {/* F2: Regional Density Context Toggle */}
        <label style={{ display: 'flex', alignItems: 'center', gap: '6px', fontSize: '11px', color: '#cbd5e1', cursor: 'pointer', padding: '4px 0', borderTop: '1px solid #334155' }}>
          <input
            type="checkbox"
            checked={showRegionalContext}
            onChange={(e) => setShowRegionalContext(e.target.checked)}
          />
          <span>Regional density context (350 km smoothing, not hotspot detection)</span>
        </label>

        <div className="legend-divider" style={{ marginTop: '8px', paddingTop: '8px', borderTop: '1px solid #334155' }} />
        <div className="legend-title" style={{ marginTop: '4px' }}>Maharashtra RTI Layer</div>
        <div className="legend-item">
          <div style={{ width: '10px', height: '10px', background: '#8b0000', borderRadius: '50%', marginRight: '6px', display: 'inline-block' }} />
          47 RTI Black Spots (NH-52)
          <span className="info-tip" style={{ marginLeft: '4px' }}>ⓘ
            <span className="tooltip-content" style={{ left: '0', transform: 'translateX(0)' }}>
              Official high-fatality locations identified by Maharashtra Police via Right to Information Act (2023–2025).
            </span>
          </span>
        </div>
      </div>
    </div>
  );
};

export default RoadSafeMap;
