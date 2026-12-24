import { test } from '@playwright/test';
import path from 'path';
import { fileURLToPath } from 'url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const SCREENSHOT_DIR = path.resolve(__dirname, '../../results/e2e/responsive');

const VIEWPORTS = [
  { name: 'mobile_390px', width: 390, height: 844 },
  { name: 'laptop_1366px', width: 1366, height: 768 },
  { name: 'desktop_1920px', width: 1920, height: 1080 },
];

test.describe('Responsive Viewport Audits (390px, 1366px, 1920px)', () => {
  for (const vp of VIEWPORTS) {
    test(`Capture views at ${vp.name}`, async ({ page }) => {
      await page.setViewportSize({ width: vp.width, height: vp.height });

      // 1. Home View
      await page.goto('/');
      await page.waitForTimeout(800);
      await page.locator('.nav-view-btn:has-text("Home")').click();
      await page.waitForTimeout(500);
      await page.screenshot({ path: path.join(SCREENSHOT_DIR, `${vp.name}_home.png`), fullPage: true });

      // 2. Route Explorer
      await page.locator('.nav-view-btn:has-text("Route Explorer")').click();
      await page.waitForTimeout(500);
      await page.screenshot({ path: path.join(SCREENSHOT_DIR, `${vp.name}_route.png`), fullPage: true });

      // 3. Hotspots & GIS
      await page.locator('.nav-view-btn:has-text("Hotspots & GIS")').click();
      await page.waitForTimeout(500);
      await page.screenshot({ path: path.join(SCREENSHOT_DIR, `${vp.name}_hotspots.png`), fullPage: true });

      // 4. ML Evaluation
      await page.locator('.nav-view-btn:has-text("ML Evaluation")').click();
      await page.waitForTimeout(500);
      await page.screenshot({ path: path.join(SCREENSHOT_DIR, `${vp.name}_mleval.png`), fullPage: true });

      // 5. Data Provenance
      await page.locator('.nav-view-btn:has-text("Data Provenance")').click();
      await page.waitForTimeout(500);
      await page.screenshot({ path: path.join(SCREENSHOT_DIR, `${vp.name}_provenance.png`), fullPage: true });
    });
  }
});
