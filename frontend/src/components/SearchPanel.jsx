import React, { useState, useRef, useEffect } from 'react';
import { Info } from 'lucide-react';

const PlaceAutocomplete = ({ label, value, onChange, placeholder }) => {
  const [query, setQuery] = useState(value || '');
  const [suggestions, setSuggestions] = useState([]);
  const [showDrop, setShowDrop] = useState(false);
  const [searching, setSearching] = useState(false);
  const debounce = useRef(null);
  const wrapper = useRef(null);

  useEffect(() => {
    setQuery(value || '');
  }, [value]);

  useEffect(() => {
    const handler = (e) => {
      if (wrapper.current && !wrapper.current.contains(e.target))
        setShowDrop(false);
    };
    document.addEventListener('mousedown', handler);
    return () => document.removeEventListener('mousedown', handler);
  }, []);

  const handleChange = (e) => {
    const val = e.target.value;
    setQuery(val);
    onChange(val);
    clearTimeout(debounce.current);
    if (val.length < 3) { setSuggestions([]); setShowDrop(false); return; }
    debounce.current = setTimeout(async () => {
      setSearching(true);
      try {
        const r = await fetch(`/api/geocode?q=${encodeURIComponent(val)}`);
        if (r.ok) {
          const d = await r.json();
          if (d && d.display_name) {
            const short = d.display_name.split(',').slice(0, 3).join(',').trim();
            setSuggestions([{
              label: d.display_name,
              short: short || d.display_name
            }]);
            setShowDrop(true);
          } else {
            setSuggestions([]);
          }
        } else {
          setSuggestions([]);
        }
      } catch {
        setSuggestions([]);
      } finally {
        setSearching(false);
      }
    }, 400);
  };

  const pick = (item) => {
    setQuery(item.short);
    onChange(item.short);
    setSuggestions([]);
    setShowDrop(false);
  };

  return (
    <div className="input-group autocomplete-wrapper" ref={wrapper}>
      <label className="input-label">{label}</label>
      <input
        className="input-field"
        type="text"
        value={query}
        onChange={handleChange}
        placeholder={placeholder}
        onFocus={() => suggestions.length > 0 && setShowDrop(true)}
        autoComplete="off"
      />
      {searching && (
        <div className="autocomplete-searching">Searching...</div>
      )}
      {showDrop && suggestions.length > 0 && (
        <div className="autocomplete-dropdown">
          {suggestions.map((s, i) => (
            <div key={i} className="autocomplete-item"
              onMouseDown={() => pick(s)}>
              {s.short}
            </div>
          ))}
        </div>
      )}
    </div>
  );
};

const MONTHS = ['Jan','Feb','Mar','Apr','May','Jun',
                'Jul','Aug','Sep','Oct','Nov','Dec'];

const SearchPanel = ({ onSearch, loading, loadingStep, loadingSteps }) => {
  const [origin, setOrigin] = useState('');
  const [dest, setDest] = useState('');
  const [hour, setHour] = useState(14);
  const [weather, setWeather] = useState('Clear');
  const [month, setMonth] = useState(6);
  const [region, setRegion] = useState('auto');

  const fmt = (h) => `${String(h).padStart(2,'0')}:00`;
  const period = (h) => h >= 5 && h < 12 ? 'Morning'
    : h >= 12 && h < 17 ? 'Afternoon'
    : h >= 17 && h < 20 ? 'Evening' : 'Night';

  const submit = () => {
    if (!origin.trim() || !dest.trim()) return;
    onSearch(origin.trim(), dest.trim(), hour, weather, month, region);
  };

  return (
    <div>
      <p className="section-title">Route Safety Intelligence</p>

      <div className="input-group">
        <label className="input-label" style={{display: 'flex', alignItems: 'center'}}>
          Domain Surface
          <span className="info-tip" style={{marginLeft: '4px'}}>
            <Info size={11} />
            <span className="tooltip-content" style={{left: '0', transform: 'translateX(0)'}}>
              RoadSafe automatically verifies geographic support against the 2D Spatial KDE surface (5.0 km hotspot layer, 350 km regional context) and crash concentration surface (US data 2016–2023) and intersects administrative RTI black spots (NH-52). Unvalidated domains fail closed.
            </span>
          </span>
        </label>
        <div className="mode-switcher">
          {['auto', 'india', 'global'].map(m => (
            <button key={m}
              className={`mode-btn ${region === m ? 'active' : ''}`}
              onClick={() => setRegion(m)}>
              {m === 'auto' ? 'Auto Domain' : m === 'india' ? 'RTI Monitor' : 'US Bench'}
            </button>
          ))}
        </div>
      </div>

      <PlaceAutocomplete
        label="From"
        value={origin}
        onChange={setOrigin}
        placeholder={region === 'india' ? 'Dhule' : 'New York, NY'}
      />
      <PlaceAutocomplete
        label="To"
        value={dest}
        onChange={setDest}
        placeholder={region === 'india' ? 'Shirpur' : 'Boston, MA'}
      />

      <div className="input-group">
        <div className="slider-row">
          <span className="input-label">Travel Time</span>
          <span className="slider-value">{fmt(hour)} · {period(hour)}</span>
        </div>
        <input type="range" min="0" max="23" value={hour}
          onChange={e => setHour(+e.target.value)} />
      </div>

      <div className="select-row">
        <div className="input-group">
          <label className="input-label">Weather</label>
          <select className="input-field" value={weather}
            onChange={e => setWeather(e.target.value)}>
            {['Clear','Rain','Snow','Fog','Cloudy'].map(w =>
              <option key={w}>{w}</option>
            )}
          </select>
        </div>
        <div className="input-group">
          <label className="input-label">Month</label>
          <select className="input-field" value={month}
            onChange={e => setMonth(+e.target.value)}>
            {MONTHS.map((m,i) =>
              <option key={m} value={i+1}>{m}</option>
            )}
          </select>
        </div>
      </div>

      {loading ? (
        <div className="loading-box">
          <div className="spinner" />
          <div className="loading-step">
            {loadingSteps?.[loadingStep] || 'Analyzing...'}
          </div>
        </div>
      ) : (
        <button className="analyze-btn" onClick={submit}>
          Analyze Route →
        </button>
      )}
    </div>
  );
};

export default SearchPanel;
