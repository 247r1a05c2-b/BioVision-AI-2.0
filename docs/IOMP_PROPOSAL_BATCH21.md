# IOMP Project Proposal — Batch 21

## Tentative Title
**BioVision AI — A Multimodal AI-Based Disease Identification, Image Verification and Intelligent Preventive Guidance System**

## Project Domain & Sub-domain
Artificial Intelligence and Machine Learning (AIML) — Healthcare, with cross-domain image-review workflows for humans, animals and plants.

## Problem Statement
Identifying diseases in humans, animals, and plants is challenging because symptoms and visual signs may be similar, while access to reliable diagnostic guidance is limited. BioVision AI proposes a multimodal system integrating Computer Vision, Machine Learning, Retrieval-Augmented Generation (RAG), and Large Language Models (LLMs) to analyze images and symptoms, identify possible diseases, verify visual findings against trusted references, and provide preventive guidance.

## Project Objectives
- Identify possible diseases using uploaded images, entity names, and symptoms.
- Analyze images and symptoms using AI/ML and Computer Vision techniques.
- Provide disease information, cautious severity context, and preventive measures using RAG and LLMs.
- Develop an analytical dashboard displaying model outputs, matching information, and independently measured performance metrics.
- Compare uploaded images with trusted disease reference images using similarity analysis when the user explicitly opts in.

## Proposed Technologies
Python, Machine Learning, Computer Vision, Multimodal AI, Gemini Vision, RAG, LLMs, PostgreSQL/SQLite, and Data Visualization.

## Keywords
Multimodal AI, Disease Identification, Computer Vision, Machine Learning, Image Processing, Image Similarity Analysis, Symptom Analysis, RAG, LLMs, Generative AI, Preventive Healthcare, Visual Verification.

## Expected Outcome
An interactive preliminary guidance system that analyzes images and symptoms to identify possible diseases in humans, animals, and plants. It provides visual similarity verification, cautious severity context, and preventive guidance to support awareness. The system assists users and is not a replacement for professional diagnosis.

## Project Team Members
1. Shaik Irfan Hussain — 247R1A05C2
2. Vigneshwar — 257R5A0507
3. Vinay — 247R1A0568

## Implementation map
1. User input: domain, subject/species name, primary image, optional symptoms and affected area.
2. Preprocessing: image validation, EXIF orientation correction, resize, RGB conversion and metadata stripping.
3. Domain identification and routing: plant, human or animal.
4. Image quality and relevance checks.
5. Optional domain-specific trained image classifier; checkpoints must be trained on licensed, labelled data.
6. Gemini Vision multimodal observations.
7. Symptom and context integration.
8. Local knowledge-base retrieval (RAG) with source references.
9. Gemini LLM explanation grounded in retrieved evidence.
10. Uncertainty gate: abstain rather than force a disease label.
11. Image relevance verification.
12. Optional user-supplied reference image comparison (perceptual similarity only).
13. Severity: no numeric disease severity claim until validated, domain-specific labels or masks are available.
14. Preventive guidance and professional referral.
15. PDF report with evidence and limitations.
16. Analytics dashboard, history and independently reviewed evaluation metrics.

## Scientific and safety notes
- A classifier softmax score is not calibrated probability or test accuracy.
- Test accuracy, precision, recall and F1 must be computed on a held-out labelled dataset and reported with class counts and split methodology.
- Perceptual similarity is not disease probability or proof that an image is a verified reference.
- Human and animal image findings are educational only; qualified clinicians/veterinarians must assess concerns.
- Plant guidance must not prescribe pesticide use without appropriate local expert advice.
- No synthetic placeholder images or unverified demo outputs may be presented as real training evidence.
