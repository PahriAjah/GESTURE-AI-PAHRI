# Version Control Policy – Gesture Math AI

This document outlines the version control practices, branching strategy, commit conventions, and release management for the `Gesture Math AI` project.

## Branching Strategy

We follow a structured branching model:

| Branch      | Purpose                               | Rules                                              |
| ----------- | ------------------------------------- | -------------------------------------------------- |
| `main`      | Production-ready code                 | Only tested and approved merges from `dev`         |
| `dev`       | Integration of new features and fixes | Feature branches are merged here after code review |
| `feature/*` | Isolated new features or improvements | Merged into `dev` after successful testing         |
| `hotfix/*`  | Urgent fixes for production issues    | Merged into `main` and back-ported to `dev`        |

## Commit Conventions

Commit messages should follow this format:

```
<type>(<scope>): <short description>
```

### Full List of Commit Types

- `feat` → **New Feature**: Introduces a new functionality or module.
- `fix` → **Bug Fix**: Corrects a defect or issue affecting functionality.
- `docs` → **Documentation**: Changes only affecting documentation.
- `style` → **Code Style**: Formatting, indentation, whitespace.
- `refactor` → **Refactoring**: Changes to the code structure.
- `perf` → **Performance**: Optimizations that improve efficiency.
- `test` → **Testing**: Adding or updating automated tests.
- `chore` → **Maintenance**: Updates to build processes or dependencies.

**Example usage:**
```
feat(camera): add camera selection dropdown UI
fix(gesture): ignore thumb in back-hand state
style(ui): lock layout width to 1560px
```

## Versioning & Releases

- Semantic Versioning (**SemVer**) is used: `MAJOR.MINOR.PATCH`
- Releases are built using `npm run build` and packaged via Electron Builder.

## 🏷️ Tags & Releases

- Every release must be **tagged** in the repository with the version number.
- Example:
```bash
git tag -a v1.0.3 -m "Stable Release: Advanced Gesture Recognition"
git push origin v1.0.3
```
