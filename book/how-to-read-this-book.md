# How to Read This Book

> The book follows the lifecycle of a soft sensor (fig. 1). Part I introduces soft sensors and the toolbox; Part II builds a soft sensor from data to measurements; Part III establishes whether it can be trusted;

Source: https://complexsystemsintelligence.github.io/pysoftsensor/book/how-to-read-this-book.html

## How to Read This Book



The book follows the lifecycle of a soft sensor (fig. [1]). Part I introduces soft sensors and the toolbox; Part II builds a soft sensor from data to measurements; Part III establishes whether it can be trusted; Part IV keeps it running in a plant; Part V applies the whole methodology to industrial problems and looks ahead. Operation feeds back into development: new data and changed conditions lead to retraining, and the chapters of Part II are revisited.

![Figure 1](https://complexsystemsintelligence.github.io/pysoftsensor/book/figures/concepts/00-structure.png)

Figure 1. The structure of the book. The five parts follow the lifecycle of a soft sensor, shown in the band below the chapters; the dashed arrow marks the return from operation to development when new data call for retraining.

The chapters build on each other, and the methods go from simple to complex within each chapter, but the book need not be read from cover to cover. Three paths through it serve different readers.

Practitioners and implementers who want to build and run a soft sensor in a plant can read chapters 1 to 4 and [7](https://complexsystemsintelligence.github.io/pysoftsensor/book/07-selecting-inputs.html#selecting-inputs), then chapters [10](https://complexsystemsintelligence.github.io/pysoftsensor/book/10-validation-and-uncertainty.html#validation-and-uncertainty) and 12 to 15, and use chapter [16](https://complexsystemsintelligence.github.io/pysoftsensor/book/16-product-quality-in-the-process.html#product-quality-in-the-process-industries) as a template for their own project. The examples of these chapters run with pip install pysoftsensor and can be adapted to plant data by replacing the simulated data sets.

Students of a course on soft sensors or process data analytics can follow Parts I–III in order; the review questions and exercises at the end of each chapter support self-study, and every example can be run and modified in a Colab notebook.

Researchers will find the state of the art and the open problems in the chapters on hybrid and recursive estimation (chapters [5](https://complexsystemsintelligence.github.io/pysoftsensor/book/05-hybrid-and-semi-mechanistic-models.html#hybrid-and-semimechanistic-models) and [6](https://complexsystemsintelligence.github.io/pysoftsensor/book/06-recursive-and-constrained-estimation.html#recursive-and-constrained-estimation)), on validation and uncertainty (chapter [10](https://complexsystemsintelligence.github.io/pysoftsensor/book/10-validation-and-uncertainty.html#validation-and-uncertainty)), on interpretability (chapter [11](https://complexsystemsintelligence.github.io/pysoftsensor/book/11-interpretable-soft-sensors.html#interpretable-soft-sensors)), and in the outlook (chapter [20](https://complexsystemsintelligence.github.io/pysoftsensor/book/20-outlook-where-soft-sensing-is.html#outlook-where-soft-sensing-is-going)), which collects the directions in which the field is moving.

Every example states the task, what is computed, what we see and the lesson; its code is cut from the example script of the chapter, which produces every number and figure of the example. All data are simulated (chapter [C](https://complexsystemsintelligence.github.io/pysoftsensor/book/c-the-running-cases.html#the-running-cases)), and the true values are known; where an example evaluates a method against the truth, it says so.

### Notation



Scalars are set in italic (y), vectors in bold lower case (𝐱), matrices in bold upper case (𝐗). A hat marks an estimate (ŷ), a bar a window average (x¯). The symbols used in more than one chapter are listed below; symbols that appear only locally are defined where they are used.



|  |
|---|
| Symbol | Meaning |
|  |
|  |  |
| y,ŷ | target (the hard-to-measure quantity) and its estimate |
| 𝐱,xj | input vector of a soft sensor; inputj |
| 𝐗,𝐲 | training input matrix (n×m, one row per laboratory result) and target vector |
| n,m | number of training samples and of inputs |
| ts,tr | sampling time and result time of a laboratory result |
| dj,w | delay of inputjand length of the averaging window |
| x¯j(ts) | average of inputjover its window before the sampling time (eq. ([3.2](https://complexsystemsintelligence.github.io/pysoftsensor/book/03-data-for-soft-sensors-from.html#x6-37001r2))) |
| 𝐛,b0 | regression coefficients and intercept |
| a | number of latent variables of a PLS or PCA model |
| 𝐭a,𝐰a,𝐩a | scores, weights and loadings of latent variablea |
| λ | penalty of ridge or Lasso regression; forgetting factor of recursive estimation; smoothing constant of the EWMA chart (the meaning is stated in each chapter) |
| 𝜃,𝛗 | parameter vector and regressor vector of a recursively estimated model |
| 𝐏 | covariance matrix of a recursive estimate |
| Σ,𝐑 | covariance of process variables; covariance of measurement noise |
| σt∣S2 | variance of the best estimate of a target from the sensors in setS(eq. ([9.1](https://complexsystemsintelligence.github.io/pysoftsensor/book/09-where-to-measure-sensor-placement.html#x12-100001r1))) |
| e,r | residual: estimate minus reference (laboratory or analyser) |
| T2, SPE | Hotelling’s statistic and squared prediction error of the applicability domain |
| α | miscoverage level of a prediction interval (1−αis the nominal coverage) |
| η | modified Harris index (share of removable error) |
| RMSE, MAE | root mean square error and mean absolute error |
| C4, MI | butane content of the column’s bottom product (mol %); melt index of polyethylene (g/10 min) |
|  |
