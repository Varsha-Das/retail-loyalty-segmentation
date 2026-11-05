# Behavioural Segmentation of Loyalty Members (Landmark Shukran case)

Loyalty tiers rank members by spend, which hides *how* they shop. This notebook builds behavioural segments that sit alongside RFM: **RFM says when to act, the segment says what to offer.** It also adds a GenAI step that drafts a campaign brief for each segment.

**Context:** Havish M Consulting internship assessment, Part B (use case 4.1) · Varsha Das · October 2026

> **Disclaimer:** This was built as an independent internship assessment for Havish M Consulting. It uses public, proxy or synthetic data only and is not affiliated with, endorsed by, or based on confidential data from the company named. Figures marked illustrative are assumptions.

## Approach
- **Data:** UCI Online Retail II (1.07M real transactions, 5,875 customers) as a public proxy for Shukran data
- **Baselines:** spend tiers (standing in for Shukran tiers) and RFM lifecycle bands
- **Model:** k-means (k = 6) on 8 behavioural features covering recency, frequency, basket value, category breadth, price index, return rate, seasonal share and kids share. Gaussian mixture was tested and rejected.
- **Validation:** fitted on Period 1 and checked out of time on Period 2, with bootstrap stability and a retention test re-fitted inside each cross-validation fold

## Key results
- **Stable segments:** bootstrap ARI 0.91, 0.885 when refitted a year later, 0.97–0.99 across random seeds
- Out of time, segments explain **about 2× more** of next-year category breadth than spend tiers, and **5–8× more** of price sensitivity, seasonal share and kids share
- **Plain rules:** a depth-4 surrogate tree reproduces the segments with 77% accuracy, so a CRM tool can apply them without the model
- **Targeting grid:** behavioural segment × RFM stage, with one campaign audience per cell
- **GenAI layer:** an LLM on Groq drafts a brief for each segment from its measured profile only, and every brief needs marketing approval before use

## Run
Open `Landmark_Shukran_Segmentation.ipynb` in Google Colab → *Runtime → Run all*. Only the GenAI cell needs a `GROQ_API_KEY`, stored in Colab secrets; everything else runs without it.

## Tech
Python · scikit-learn · pandas · SHAP · Matplotlib · Groq LLM API
