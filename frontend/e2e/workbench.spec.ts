import { expect, test } from '@playwright/test';

test('runs smoke and RAG experiments, records human review, and compares runs', async ({ page }) => {
  await page.goto('/');
  await expect(page.getByRole('heading', { name: 'LLM Evaluation Lab' })).toBeVisible();

  // Launch the deterministic smoke experiment
  await page.getByRole('button', { name: 'Run smoke' }).click();
  await expect(page.getByText('What is the default port?')).toBeVisible({ timeout: 15_000 });

  // Record a human review label and verify live Cohen's kappa calibration appears
  await page.getByRole('button', { name: 'Pass' }).first().click();
  await expect(page.getByText('Human reviewed')).toBeVisible();
  await expect(page.getByText("Cohen's κ")).toBeVisible();

  // Launch the offline BM25 RAG smoke experiment and verify retrieval metrics
  await page.getByRole('button', { name: 'Run support-rag-smoke' }).click();
  await expect(page.getByText('18/20 (90% @3)')).toBeVisible({ timeout: 15_000 });
  await expect(page.getByText('0.842')).toBeVisible();

  // Run smoke a second time and compare two runs side by side
  await page.getByRole('button', { name: 'Run smoke' }).click();
  await expect(page.getByText('What is the default port?')).toBeVisible({ timeout: 15_000 });

  await page.getByRole('button', { name: 'Compare runs' }).click();
  await expect(page.getByRole('heading', { name: 'Compare runs' })).toBeVisible();
  await expect(page.getByText('McNemar exact p')).toBeVisible();
});
