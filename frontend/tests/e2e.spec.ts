import { test, expect } from '@playwright/test';
import path from 'path';
import { fileURLToPath } from 'url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const SCREENSHOT_DIR = path.resolve(__dirname, '../../results/e2e');

test.describe.serial('RoadSafe Comprehensive E2E Verification Suite (J1-J13)', () => {
  let consoleErrors: string[] = [];
  let failedRequests: string[] = [];

  test.beforeEach(async ({ page }) => {
    consoleErrors = [];
    failedRequests = [];

    page.on('console', msg => {
      if (msg.type() === 'error') {
        const text = msg.text();
        if (!text.includes('favicon')) {
          consoleErrors.push(text);
        }
      }
    });

    page.on('requestfailed', req => {
      const url = req.url();
      if (!url.includes('favicon') && !url.includes('tile.openstreetmap.org') && !url.includes('cartocdn')) {
        failedRequests.push(`${req.method()} ${url}: ${req.failure()?.errorText}`);
      }
    });
  });

  // J1: Load + Hotspots Visible
  test('J1 - Load and Hotspots Visible', async ({ page }) => {
    await page.goto('/');

    // Check branding
    await expect(page.locator('text=RoadSafe').first()).toBeVisible({ timeout: 10000 });
    await expect(page.locator('text=Road Safety Intelligence System')).toBeVisible();

    // Verify dynamic stats in navbar (500k records, 47 RTI sites, dynamic KDE cells)
    await expect(page.locator('.nav-stat-num:has-text("500k")')).toBeVisible({ timeout: 10000 });
    await expect(page.locator('.nav-stat-num:has-text("47")')).toBeVisible();
    await expect(page.locator('.nav-stat-num:has-text("7.7M")')).not.toBeVisible();

    // Verify Home View landing
    await expect(page.locator('text=RoadSafe: Explainable Spatial-Temporal Route Safety System')).toBeVisible({ timeout: 10000 });

    // Switch to Route Explorer to verify map
    await page.click('button.nav-view-btn:has-text("Route Explorer")');
    const map = page.locator('.leaflet-container');
    await expect(map).toBeVisible({ timeout: 10000 });

    // Wait for KDE raster / hotspot layer
    await page.waitForTimeout(2000);
    const legend = page.locator('.map-legend');
    await expect(legend).toBeVisible({ timeout: 10000 });
    await expect(page.locator('.legend-title:has-text("2D Spatial KDE")')).toBeVisible();

    // Screenshot J1
    await page.screenshot({ path: path.join(SCREENSHOT_DIR, 'J1.png'), fullPage: true });
  });

  // J2: NY -> Boston supported with metrics
  test('J2 - New York to Boston Supported with Metrics', async ({ page }) => {
    await page.goto('/');
    await page.click('button.nav-view-btn:has-text("Route Explorer")');

    // Enter origin & destination
    const inputs = page.locator('.input-field[type="text"]');
    await inputs.nth(0).fill('New York');
    await inputs.nth(1).fill('Boston');

    // Click analyze button
    await page.click('button:has-text("Analyze Route")');

    // Verify supported status
    await expect(page.locator('text=Fully Supported').first()).toBeVisible({ timeout: 15000 });

    // Verify metrics panel
    await expect(page.locator('text=Peak Calibrated Risk')).toBeVisible({ timeout: 10000 });
    await expect(page.locator('text=Peak Concentration')).toBeVisible();
    await expect(page.locator('text=In Top Decile Cells')).toBeVisible();

    // Verify SHAP feature attribution with balanced prior probability (D6)
    await expect(page.locator('text=Feature Attribution (SHAP)')).toBeVisible();
    await expect(page.locator('text=association, not cause').first()).toBeVisible();
    await expect(page.locator('text=50.0%')).toBeVisible();

    // Screenshot J2
    await page.screenshot({ path: path.join(SCREENSHOT_DIR, 'J2.png'), fullPage: true });
  });

  // J3: Paris -> Berlin unsupported (fail-closed, no fake scores)
  test('J3 - Paris to Berlin Unsupported (No Fake Scores)', async ({ page }) => {
    await page.goto('/');
    await page.click('button.nav-view-btn:has-text("Route Explorer")');

    const inputs = page.locator('.input-field[type="text"]');
    await inputs.nth(0).fill('Paris');
    await inputs.nth(1).fill('Berlin');

    await page.click('button:has-text("Analyze Route")');

    // Verify out of domain notice
    await expect(page.locator('text=Unsupported Prediction Domain').first()).toBeVisible({ timeout: 15000 });
    await expect(page.locator('text=Out of Domain').first()).toBeVisible();
    await expect(page.locator('text=strictly refuses to extrapolate')).toBeVisible();

    // Strict assertion: NO risk score badges or metrics shown
    await expect(page.locator('text=In Top Decile Cells')).not.toBeVisible();
    await expect(page.locator('text=Peak Calibrated Risk')).not.toBeVisible();
    await expect(page.locator('text=Overall Risk')).not.toBeVisible();

    // Screenshot J3
    await page.screenshot({ path: path.join(SCREENSHOT_DIR, 'J3.png'), fullPage: true });
  });

  // J4: Dhule -> Shirpur shows RTI evidence
  test('J4 - Dhule to Shirpur Shows RTI Evidence', async ({ page }) => {
    await page.goto('/');
    await page.click('button.nav-view-btn:has-text("Route Explorer")');

    const inputs = page.locator('.input-field[type="text"]');
    await inputs.nth(0).fill('Dhule');
    await inputs.nth(1).fill('Shirpur');

    await page.click('button:has-text("Analyze Route")');

    // Status is unsupported / out of domain
    await expect(page.locator('text=Unsupported Prediction Domain').first()).toBeVisible({ timeout: 15000 });

    // Verify RTI evidence section appears for NH-52
    await expect(page.locator('text=Maharashtra Police RTI Black Spots (NH-52)')).toBeVisible({ timeout: 10000 });
    await expect(page.locator('text=Monitored Police Black Spot(s) Nearby').first()).toBeVisible();

    // Screenshot J4
    await page.screenshot({ path: path.join(SCREENSHOT_DIR, 'J4.png'), fullPage: true });
  });

  // J5: Hotspots & GIS Decision Support and Investigations (47 sites, Garwood CI, Ranking Rule)
  test('J5 - Hotspots Decision Support and Investigations', async ({ page }) => {
    await page.goto('/');
    await page.click('button.nav-view-btn:has-text("Hotspots & GIS")');

    // Check heading
    await expect(page.locator('h1:has-text("Hotspot Analytics & Spatial Intelligence")')).toBeVisible({ timeout: 10000 });

    // Switch to Decision Support & Investigations subtab
    await page.click('button:has-text("Decision Support & Investigations")');

    // Check priority breakdown cards (> 0 sites)
    await expect(page.locator('text=Priority 1 (Critical)').first()).toBeVisible();
    await expect(page.locator('text=Priority 2 (High)').first()).toBeVisible();
    await expect(page.locator('text=Priority 3 (Monitoring)').first()).toBeVisible();

    // Check explicit ranking rule
    await expect(page.locator('text=Explicit Ranking Rule')).toBeVisible();

    // Check table loaded with police stations and non-empty Garwood CIs
    const table = page.locator('table').last();
    await expect(table).toBeVisible();
    await expect(page.locator('text=SHIRPUR').or(page.locator('text=SONGIR')).first()).toBeVisible();

    // Assert Garwood CI is not blank or '[-]'
    const pageText = await table.textContent();
    expect(pageText).not.toContain('[-]');

    // Screenshot J5
    await page.screenshot({ path: path.join(SCREENSHOT_DIR, 'J5.png'), fullPage: true });
  });

  // J6: Zero console errors and zero failed requests across all primary views
  test('J6 - Zero Console Errors and Zero Failed Requests Across Views', async ({ page }) => {
    const errors: string[] = [];
    const failed: string[] = [];

    page.on('console', msg => {
      if (msg.type() === 'error') {
        const text = msg.text();
        if (!text.includes('favicon')) {
          errors.push(text);
        }
      }
    });

    page.on('requestfailed', req => {
      const url = req.url();
      if (!url.includes('favicon') && !url.includes('tile.openstreetmap.org') && !url.includes('cartocdn')) {
        failed.push(`${req.method()} ${url}`);
      }
    });

    // Rapid navigation pass across all views
    await page.goto('/');
    await page.waitForTimeout(1000);

    const views = ['Home', 'Route Explorer', 'Dashboard', 'Hotspots & GIS', 'ML Evaluation', 'Data Provenance'];
    for (const v of views) {
      await page.click(`button.nav-view-btn:has-text("${v}")`);
      await page.waitForTimeout(600);
    }

    // Assert zero console errors and zero failed requests
    expect(errors, `Expected zero console errors, found: ${errors.join('; ')}`).toEqual([]);
    expect(failed, `Expected zero failed requests, found: ${failed.join('; ')}`).toEqual([]);

    // Screenshot J6
    await page.screenshot({ path: path.join(SCREENSHOT_DIR, 'J6.png'), fullPage: true });
  });

  // J7: Dashboard View (MoRTH 2024 National Statistics & States Table)
  test('J7 - Dashboard View with MoRTH Statistics', async ({ page }) => {
    await page.goto('/');
    await page.click('button.nav-view-btn:has-text("Dashboard")');

    // Verify headings & KPIs
    await expect(page.locator('h1:has-text("National Safety & Corridor Intelligence Dashboard")')).toBeVisible({ timeout: 10000 });
    await expect(page.locator('text=Total Indian Crashes (2024)')).toBeVisible();
    await expect(page.locator('text=Total Road Fatalities (2024)')).toBeVisible();
    await expect(page.locator('text=Vulnerable Road Users (VRU)')).toBeVisible();

    // Verify reconciled MoRTH national totals
    await expect(page.locator('text=487,707').first()).toBeVisible({ timeout: 10000 });
    await expect(page.locator('text=177,175').first()).toBeVisible({ timeout: 10000 });
    await expect(page.locator('text=69.1%')).toBeVisible();

    // Verify MoRTH states table (36 jurisdictions, no VRU broadcast column)
    await expect(page.locator('h2:has-text("MoRTH 2024 State & Union Territory Breakdown")')).toBeVisible();
    await expect(page.locator('.state-name-cell:has-text("Tamil Nadu")').or(page.locator('.state-name-cell:has-text("Uttar Pradesh")')).first()).toBeVisible({ timeout: 10000 });
    await expect(page.locator('th:has-text("Vulnerable User Share")')).not.toBeVisible();

    // Screenshot J7
    await page.screenshot({ path: path.join(SCREENSHOT_DIR, 'J7.png'), fullPage: true });
  });

  // J8: 1D Chainage Strip-Map (KDE Density & Corridor Filtering)
  test('J8 - 1D Chainage Strip-Map and Filtering', async ({ page }) => {
    await page.goto('/');
    await page.click('button.nav-view-btn:has-text("Hotspots & GIS")');

    // Verify 1D Linear Chainage heading
    await expect(page.locator('text=1D Linear Chainage Hotspot Analysis')).toBeVisible({ timeout: 10000 });

    // Verify corridor filter buttons
    const allBtn = page.locator('button:has-text("All Corridors")');
    const nh9Btn = page.locator('button:has-text("NH-9 (Pune-Solapur)")');
    const nh2Btn = page.locator('button:has-text("NH-2 (Barwa-Adda)")');

    await expect(allBtn).toBeVisible();
    await expect(nh9Btn).toBeVisible();
    await expect(nh2Btn).toBeVisible();

    // Click NH-9 filter and assert > 0 segments returned (never 0)
    await nh9Btn.click();
    await page.waitForTimeout(500);
    const tableRows = page.locator('tbody tr');
    const countNH9 = await tableRows.count();
    expect(countNH9).toBeGreaterThan(0);

    // Click NH-2 filter and assert > 0 segments returned
    await nh2Btn.click();
    await page.waitForTimeout(500);
    const countNH2 = await tableRows.count();
    expect(countNH2).toBeGreaterThan(0);

    // Screenshot J8
    await page.screenshot({ path: path.join(SCREENSHOT_DIR, 'J8.png'), fullPage: true });
  });

  // J9: ML Evaluation View (Reconciled Diagnostics, Baselines, Platt Calibration)
  test('J9 - ML Evaluation View with Diagnostics', async ({ page }) => {
    await page.goto('/');
    await page.click('button.nav-view-btn:has-text("ML Evaluation")');

    // Verify heading and leakage guarantee
    await expect(page.locator('h1:has-text("Machine Learning Evaluation & Explainability")')).toBeVisible({ timeout: 10000 });
    await expect(page.locator('text=Strict Pre-Crash Feature Constraint (Zero Data Leakage)')).toBeVisible();

    // Verify 3 validation schemes
    await expect(page.locator('text=Random 5-Fold CV').first()).toBeVisible();
    await expect(page.locator('text=Spatial State Holdout').first()).toBeVisible();
    await expect(page.locator('text=Temporal Holdout').first()).toBeVisible();

    // Verify confusion matrix matches saved test predictions
    await expect(page.locator('text=122,360')).toBeVisible(); // TN
    await expect(page.locator('text=57,785')).toBeVisible();  // FP
    await expect(page.locator('text=2,092')).toBeVisible();   // FN
    await expect(page.locator('text=1,949')).toBeVisible();   // TP

    // Verify baselines side-by-side
    await expect(page.locator('text=Standardized Logistic Regression')).toBeVisible();
    await expect(page.locator('text=HistGradientBoosting')).toBeVisible();

    // Screenshot J9
    await page.screenshot({ path: path.join(SCREENSHOT_DIR, 'J9.png'), fullPage: true });
  });

  // J10: Data Provenance View (Full 5-Dataset Inventory & Guardrails)
  test('J10 - Data Provenance and Scientific Governance', async ({ page }) => {
    await page.goto('/');
    await page.click('button.nav-view-btn:has-text("Data Provenance")');

    // Verify headings
    await expect(page.locator('h1:has-text("Data Provenance, Lineage & Scientific Governance")')).toBeVisible({ timeout: 10000 });

    // Verify guardrails
    await expect(page.locator('text=1. Zero Fake Coordinates')).toBeVisible();
    await expect(page.locator('text=2. Zero Data Leakage')).toBeVisible();
    await expect(page.locator('text=3. Fail-Closed Routing')).toBeVisible();

    // Verify dataset cards
    await expect(page.locator('text=US Accidents (2016–2023) Sub-sample')).toBeVisible();
    await expect(page.locator('text=Indian Highway Concession Microdata (HK-PS-BAEL)')).toBeVisible();
    await expect(page.locator('text=Maharashtra Police RTI Highway Surveillance')).toBeVisible();
    await expect(page.locator('text=MoRTH 2024 National Crash Statistics')).toBeVisible();
    await expect(page.locator('text=Synthetic & Noise Datasets (Quarantined)')).toBeVisible();

    // Screenshot J10
    await page.screenshot({ path: path.join(SCREENSHOT_DIR, 'J10.png'), fullPage: true });
  });

  // J11: LA to Las Vegas Route Variance, Risk-Distance Profile & Ordinals (D6, D7)
  test('J11 - LA to Las Vegas Route Risk Variance and Elevation Profile', async ({ page }) => {
    await page.goto('/');
    await page.click('button.nav-view-btn:has-text("Route Explorer")');

    const inputs = page.locator('.input-field[type="text"]');
    await inputs.nth(0).fill('Los Angeles');
    await inputs.nth(1).fill('Las Vegas');

    await page.click('button:has-text("Analyze Route")');

    // Verify supported status
    await expect(page.locator('text=Fully Supported').first()).toBeVisible({ timeout: 15000 });

    // Verify Risk-Distance Profile Chart (D7)
    await expect(page.locator('text=Risk Profile Along Corridor').first()).toBeVisible({ timeout: 10000 });
    await expect(page.locator('text=Calibrated probability (%) and corridor concentration')).toBeVisible();

    // Verify ordinal formatting (D6): should say '2nd' or '3rd', NEVER '2th' or '3th'
    const resultsText = await page.textContent('.results-panel');
    expect(resultsText).not.toContain('2th');
    expect(resultsText).not.toContain('3th');

    // Screenshot J11
    await page.screenshot({ path: path.join(SCREENSHOT_DIR, 'J11.png'), fullPage: true });
  });

  // J12: Mobile 390px Viewport Map-First Bottom Sheet Layout (D9)
  test('J12 - Mobile 390px Map-First Layout', async ({ page }) => {
    await page.setViewportSize({ width: 390, height: 844 });
    await page.goto('/');
    await page.click('button.nav-view-btn:has-text("Route Explorer")');

    // Verify map is visible in mobile layout
    const map = page.locator('.leaflet-container');
    await expect(map).toBeVisible({ timeout: 10000 });

    // Verify sidebar functions as a bottom sheet drawer
    const sidebar = page.locator('.sidebar');
    await expect(sidebar).toBeVisible();

    // Verify bottom sheet styles
    const boundingBox = await sidebar.boundingBox();
    expect(boundingBox).not.toBeNull();
    if (boundingBox) {
      // Bottom sheet is docked at bottom of screen
      expect(boundingBox.y + boundingBox.height).toBeGreaterThan(700);
    }

    // Screenshot J12
    await page.screenshot({ path: path.join(SCREENSHOT_DIR, 'J12_mobile_390px.png'), fullPage: false });
  });

  // J13: Strict Content Audit Assertion Across All Views
  test('J13 - Strict Content Audit Assertion Against Bad Formats', async ({ page }) => {
    await page.goto('/');

    const views = ['Home', 'Route Explorer', 'Dashboard', 'Hotspots & GIS', 'ML Evaluation', 'Data Provenance'];
    for (const v of views) {
      await page.click(`button.nav-view-btn:has-text("${v}")`);
      await page.waitForTimeout(600);

      const bodyText = await page.textContent('body');
      expect(bodyText).not.toContain('2th');
      expect(bodyText).not.toContain('3th');
      expect(bodyText).not.toContain('undefined');
      expect(bodyText).not.toContain('4.61L');
      expect(bodyText).not.toContain('1.68L');
    }
  });
});
