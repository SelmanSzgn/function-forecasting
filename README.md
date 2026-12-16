# Function continuation forecasting from past covariates with application to sensor data
Selman Sezgin, Julien Jacques, Kahina Mokrani, Sylvain Allio
2026-12-01

### Citation

Submitted to Computo.

### Badges

[![build and
publish](https://github.com/computorg/template-computo-python/actions/workflows/build.yml/badge.svg)](https://github.com/computorg/template-computo-python/actions/workflows/build.yml)
[![reviews](https://img.shields.io/badge/review-report-blue)](https://github.com/computorg/template-computo-python/issues?q=is%3Aopen+is%3Aissue+label%3Areview)
[![SWH](https://archive.softwareheritage.org/badge/origin/https://github.com/computorg/template-computo-python)](https://archive.softwareheritage.org/browse/origin/?origin_url=https://github.com/computorg/template-computo-python)
[![DOI:10.5072/computo.0000](https://img.shields.io/badge/DOI-10.5072%2Fcomputo.0000-034E79.svg)](https://doi.org/10.5072/computo.0000)
[![Creative Commons
License](https://i.creativecommons.org/l/by/4.0/80x15.png)](http://creativecommons.org/licenses/by/4.0/)

### Authors’ affiliations

- Selman Sezgin (Université Lumière Lyon 2)
- [Julien Jacques](https://eric.univ-lyon2.fr/jjacques/) (Université Lumière Lyon 2)
- Kahina Mokrani (Orange)
- Sylvain Allio (Orange)

### Abstract

Functional data analysis represents data as smooth functions rather than
finite-dimensional vectors, which allows a natural modeling of variables
that evolve and interact over time. Despite significant advances in the
field, little work has been devoted to forecasting the future of a
function over a given horizon from its past and from the past of
functional covariates, which are themselves not observed beyond the
forecast origin. In this work, we show that this problem can be
addressed by a linear function-on-function regression, in which the past
of the target is one more functional predictor. By expanding the
predictors, the functional intercept and the coefficient functions in
B-spline bases, and by penalizing the $L^2$ norms of the coefficient
functions, we derive the estimator in closed form. A theoretical
analysis bounds its predictive risk by a bias term and a variance term
proportional to the number of parameters, and establishes that it
decreases inversely to the number of observed future values. A
simulation study based on a concurrent functional model illustrates the
good performance of the method, which provides the most accurate
forecasts at all the horizons considered and benefits substantially from
the past of the covariates. Finally, experiments on the Cycling dataset
show that this functional regression is comparable to or more accurate
than a functional reconstruction method and non-functional methods
applied to the discretized curves, and that the covariates only slightly
improve its forecasts. Python code reproducing all experiments is
publicly available.
