const path = require('path');
const fs = require('fs');
const { chromium } = require(path.resolve(__dirname, '../frontend/node_modules/@playwright/test'));

(async () => {
  const resultsDir = path.resolve(__dirname, '../results');
  if (!fs.existsSync(resultsDir)) {
    fs.mkdirSync(resultsDir, { recursive: true });
  }

  const browser = await chromium.launch({ headless: true });
  const context = await browser.newContext({
    viewport: { width: 1366, height: 768 }
  });
  const page = await context.newPage();

  console.log('Capturing Whole US map view at 1366x768...');
  await page.goto('http://127.0.0.1:5173/');
  await page.waitForLoadState('networkidle');

  // Navigate to Route Explorer where map is rendered
  await page.click('button.nav-view-btn:has-text("Route Explorer")');
  await page.waitForTimeout(3000); // Allow tiles and 5 km KDE canvas to render

  const usMapPath = path.join(resultsDir, 'hotfix_us_map_1366.png');
  await page.screenshot({ path: usMapPath, fullPage: false });
  console.log(`Saved US map view to ${usMapPath}`);

  console.log('Capturing LA -> Las Vegas route view at 1366x768...');
  // Fill inputs
  const inputs = page.locator('.input-field[type="text"]');
  await inputs.nth(0).fill('Los Angeles');
  await inputs.nth(1).fill('Las Vegas');
  await page.click('button:has-text("Analyze Route")');

  // Wait for route and metrics to fully render
  await page.waitForSelector('text=Fully Supported', { timeout: 20000 });
  await page.waitForTimeout(3000); // Allow route casing and risk profile chart to render

  const routePath = path.join(resultsDir, 'hotfix_la_lv_route_1366.png');
  await page.screenshot({ path: routePath, fullPage: false });
  console.log(`Saved LA -> Las Vegas route view to ${routePath}`);

  await browser.close();
  console.log('All screenshots captured successfully.');
})();
