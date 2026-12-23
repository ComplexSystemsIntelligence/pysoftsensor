# Preface

> The quality of a product is often known only hours after it has been made. A sample is taken, carried to the laboratory, analysed and entered into the information system – and by the time the result appears on the operator’s…

Source: https://complexsystemsintelligence.github.io/pysoftsensor/book/preface.html

## Preface



The quality of a product is often known only hours after it has been made. A sample is taken, carried to the laboratory, analysed and entered into the information system – and by the time the result appears on the operator’s screen, the process has moved on. Online analysers close part of the gap, but they are expensive, need constant maintenance and fail at the worst moment. Between two laboratory results the operator steers by experience and by the temperatures, pressures and flows that the control system records every few seconds.

A soft sensor turns these routine measurements into a continuous estimate of the hard-to-measure quantity. The idea is half a century old – inferential control was formulated in the 1970s [[1]] and the term soft sensor became common in the early 1990s [[2]] – and it has become one of the most widespread applications of data-driven modelling in industry [[3], [4]]. Today almost every refinery, polymer plant and fermentation facility runs some, and the major automation vendors sell soft sensor modules as part of their advanced control and digital twin products.

Building a soft sensor is easy: a few lines of Python fit a regression model to historical data. Keeping it right for years is not. Laboratory results arrive late and occasionally wrong, instruments drift, the feed changes, a heat exchanger fouls, a controller is retuned, a new product grade is introduced – and the model that looked excellent in the project report slowly becomes a source of confident errors. Surveys of industrial practice have long identified maintenance, not model building, as the main obstacle to the wider use of soft sensors [[3], [5], [6]].

This book is therefore organised around the lifecycle of a soft sensor. It follows a soft sensor from the definition of its purpose through data preparation, input selection, modelling, recursive estimation, validation and release to deployment, monitoring, continuous validation, adaptation and, eventually, retirement. The guiding principle is that a soft sensor running in a plant is a piece of measurement equipment: it needs a data sheet, a known range of validity, a calibration procedure, a maintenance plan and someone responsible for it. The modern name for this discipline is MLOps, and the book adapts its ideas, in particular the CRISP-ML(Q) process model [[7]], to the conditions of process plants.

The view of a soft sensor taken here is deliberately broad. A soft sensor may be a regression model of a quality variable, a recursive estimator of unmeasured inputs or parameters, a state estimator built on a first-principles model, or an energy target that estimates how much fuel a well-run plant would need. All of them estimate what is not measured from what is, and all of them share the same lifecycle.

### Who is this book for?

The book is written for process, control and data engineers who build or maintain soft sensors, for MSc and PhD students of chemical, process and control engineering and of data science, and for everyone who wants to understand what it takes to run a data-driven model next to a process.

It is written equally for those who will implement soft sensors in plants. Modern process control systems are increasingly open: the NAMUR Open Architecture adds a monitoring and optimisation domain beside the core control system [[8]], OPC UA gives standard, secure access to process data [[9]], modular plants describe their equipment and services with the Module Type Package [[10]], and several control systems and edge platforms run Python directly. A soft sensor developed in Python can therefore be integrated into the plant with little translation, and the same object that was validated in development can run in operation. We see this as one of the strengths of the book: its methods, code and lifecycle records are meant to serve as a basis for industrial integration, not only for study (section [1.6](https://complexsystemsintelligence.github.io/pysoftsensor/book/01-soft-sensors-closing-the-measurement.html#how-soft-sensors-are-built-into-a-plant) and chapter [12](https://complexsystemsintelligence.github.io/pysoftsensor/book/12-deployment-and-industrial-integration.html#deployment-and-industrial-integration)).

No prior knowledge of soft sensors is assumed. A working knowledge of linear algebra, basic statistics and Python helps; the mathematical background of the key methods is summarised in chapter [D](https://complexsystemsintelligence.github.io/pysoftsensor/book/d-mathematical-summary.html#mathematical-summary), and the general methods of data science on which the book builds are introduced in the companion textbook [[11]].

### How the book is organised

Part I explains what soft sensors are, why they are needed, how they are built into plants, and how the pysoftsensor toolbox supports their lifecycle. Part II builds a soft sensor step by step: data from the historian and the laboratory, data-driven models from simple to complex, first-principles and hybrid models, recursive estimation, the selection of inputs, data reconciliation and fusion, and the placement of sensors. Part III is about trust: honest validation, uncertainty and interpretability. Part IV covers operation: deployment and industrial integration, monitoring and continuous validation, adaptation, and the MLOps practices and industrial organisation that tie the lifecycle together. Part V applies the methodology to product quality, spectroscopy, energy monitoring and manufacturing, and closes with an outlook on the future of the field. A reading guide with a map of the book follows this preface.

### Simulated plants

The chapters work on simulated plants generated by the companion package (chapter [C](https://complexsystemsintelligence.github.io/pysoftsensor/book/c-the-running-cases.html#the-running-cases)); no data of real plants are used, and every data set in the book is simulated. Each simulator returns not only the data a plant engineer would see – the historian, the laboratory table, the analyser readings – but also the true quantity at every time step and a list of the faults and drifts that were planted in the data. Every method can therefore be judged against the truth, which is impossible with real plant data. A simulated debutanizer column (the Pannon Column), whose bottom butane content is estimated from tray temperatures, accompanies most chapters; a polyethylene reactor, spectra of a blend, a furnace, a blending tank, an assembly line and a machine tool appear where their problems are discussed. The names of the simulated plants are labels, not real units.

### The pysoftsensor toolbox

Every number, table and data figure in the book is computed with pysoftsensor, an open-source Python package written for this book. It covers the whole lifecycle – data preparation, input selection, models, recursive and constrained estimation, data fusion, validation, explanation, deployment, monitoring, continuous validation, adaptation and lifecycle records – and builds only on NumPy, pandas, SciPy and scikit-learn [[12]]. Each chapter is backed by an example script; the code shown in the book is cut from these scripts, and a link under each listing leads to the script in the online gallery and to a notebook that runs in Google Colab. chapter [A](https://complexsystemsintelligence.github.io/pysoftsensor/book/a-api-reference.html#api-reference) summarises the interface of the package, and chapter [B](https://complexsystemsintelligence.github.io/pysoftsensor/book/b-the-example-gallery.html#the-example-gallery) lists the example scripts. Install the package with

```
pip install pysoftsensor
```

The documentation, the gallery of examples, the interactive apps and the web edition of this book are at [\fcdocs](https://complexsystemsintelligence.github.io/pysoftsensor/book/\fcdocs). Two companion books of the series are referred to throughout. Data Reconciliation in Python [[13]] treats balances, gross errors, measurement network design and reconciliation-based soft sensors in depth, so that reconciliation is treated only briefly here; the Data Science textbook [[11]] introduces the general methods – data preparation, dimensionality reduction, regression, classification, model evaluation, anomaly detection, time series – on which this book builds. Links in the text point to the relevant chapters of both.

### Conventions

Each chapter opens with a roadmap, the learning outcomes and a task card that places the chapter in the lifecycle, and closes with a summary, a short transition to the next chapter, review questions and exercises. Methods are introduced through numbered examples: each states the task, what is computed, what we see and the lesson, and shows the code that computes it – the first examples of the book are taken from everyday life. A box titled The method in brief summarises each method in a few steps. Boxes with sample prompts show how to ask an AI assistant for help with the chapter’s tasks – with the instruction to mark uncertainty and never to invent references, because a language model is a useful colleague but not a source. The notation is listed after the reading guide.

### Acknowledgements

The book builds on two decades of soft sensor research at the University of Pannonia, much of it carried out with industrial partners. We thank our former and present colleagues and doctoral students, in particular Barbara Farsang and Balázs Feil, whose work on soft sensor development, maintenance and semi-mechanistic models is summarised in several chapters, and the members of the HUN-REN–PE Complex Systems Research Group for many discussions. The research was supported by the National Research, Development and Innovation Office of Hungary (NKFIH) under grant ADVANCED_26-157695.

Veszprém, December 2026
János Abonyi, Tibor Kulcsár, Pál Péter Hanzelik, Alex Kummer
