# QA Bank Pipeline Refactor

Refactor version of `QandA_Bank` with the same core pipeline logic and reduced noise.

## What is kept
- LLM classify and clean `expected_result` into: `direct_answer`, `explanation`, `hint`, `template`, `invalid`
- LLM relevance filter into `keep` and `remove`
- Build nested QA dataset format: `subject -> class_name -> items`
- Upsert to Qdrant with dense + sparse vectors (Vietnamese embedding + BM25)

## Folder structure
```text
qa_bank_pipeline_refactor/
  scripts/
    step_1_classify.py
    step_2_filter_relevance.py
    step_3_transform_dataset.py
    step_4_upsert_qdrant.py
  src/qa_pipeline/
    dataset_utils.py
    io_utils.py
    steps/
      classify_expected_result.py
      filter_relevance.py
      transform_dataset.py
      upsert_qdrant.py
  requirements.txt
  README.md
```

## Setup
```powershell
cd E:\QuangNV\Tool_support\Refactor\qa_bank_pipeline_refactor
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```

Set env vars:
```powershell
$env:OPENAI_API_KEY="your_openai_api_key"
$env:QDRANT_URL="http://100.65.71.50:6333/"
$env:QDRANT_API_KEY=""   # optional
```

## Pipeline usage
1) Classify expected_result
```powershell
python .\scripts\step_1_classify.py --input "E:\QuangNV\Tool_support\QandA_Bank\dataset\dataset_extract_from_book_20112025.json" --output-dir ".\output\classified"
```

2) Filter relevance
```powershell
python .\scripts\step_2_filter_relevance.py --input ".\output\classified\all_classified.json" --output-dir ".\output\relevance" --answer-field clean_form
```

3) Transform to nested dataset (subject/class format)
```powershell
python .\scripts\step_3_transform_dataset.py --input ".\output\relevance\keep.json" --output ".\output\dataset_nested.json" --use-clean-form
```

4) Upsert to Qdrant
```powershell
python .\scripts\step_4_upsert_qdrant.py --dataset ".\output\dataset_nested.json" --dense-model "E:\QuangNV\Tool_support\QandA_Bank\models\Vietnamese_Embedding" --collection qa_bank_collection_backup_refactor
```

## Notes
- This refactor removes notebook-only experiments and keeps production pipeline steps.
- No API key is hardcoded.
- You can commit this folder directly as a clean backup.
