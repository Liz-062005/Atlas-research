# Atlas Research Frontend

The frontend is a React application built with Vite. It provides the research desk, comparative evidence matrix, research gap analysis, PDF upload and PDF-only question answering, and report and matrix export views. Scanned PDF uploads can use the backend's optional local Tesseract OCR support.

## Run locally

From this directory, install the dependencies and start the Vite development server:

```powershell
npm.cmd install
npm.cmd run dev
```

By default, the frontend sends API requests to `http://127.0.0.1:8000`. Start the FastAPI backend separately from the project root as described in the root [README](../README.md). To use a different backend URL, set `VITE_API_URL` in a local frontend environment file; do not commit that file.

## Available scripts

- `npm.cmd run dev` - start the development server.
- `npm.cmd run build` - create a production build in `dist/`.
- `npm.cmd run test` - run the frontend Node.js tests.
- `npm.cmd run lint` - run Oxlint.
