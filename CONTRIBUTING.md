# Contributing to Webpage Q&A RAG Assistant

Thank you for choosing to contribute to the Webpage Q&A RAG Assistant! We welcome issues, suggestions, and pull requests to make this extension better.

## 🤝 Code of Conduct
This project adheres to the contributor covenant [Code of Conduct](CODE_OF_CONDUCT.md). By participating, you are expected to uphold this code.

## ⚙️ Development Workflow

1.  **Fork the Repository**: Create your own fork and clone it locally.
2.  **WSL Virtual Environment**: Set up your local environment in WSL to ensure optimal file access speeds for ChromaDB:
    ```bash
    cd backend
    python3 -m venv .venv
    source .venv/bin/activate
    pip install -r requirements-dev.txt
    ```
3.  **Create a Branch**: Use logical prefixes:
    *   `feature/your-feature-name`
    *   `bugfix/issue-description`
4.  **Local Coding Standards**:
    *   Write clean, documented Python code.
    *   Avoid introducing direct dependencies on heavy RAG/LLM orchestrators (like LangChain or LlamaIndex); maintain the lightweight hand-rolled structure.
    *   All FastAPI endpoints should handle CPU-bound tasks in standard `def` thread-pool routes.

## 🧪 Testing Verification
Before submitting a pull request, you **must** run the local test suite and ensure all tests pass:
```bash
cd backend
pytest
```
If you are modifying vector store queries, prompt templates, or embedding configurations, add corresponding unit tests under `backend/tests/`.

## 📮 Submitting a Pull Request
1.  Verify that `pytest` reports 100% completion.
2.  Format your commit messages cleanly.
3.  Fill out the [Pull Request Template](.github/pull_request_template.md).
4.  Reference any associated issues in the PR description (e.g. `Closes #12`).
