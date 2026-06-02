# Paper's Method

## Key Contribution

LIME-LLM replaces deletion-noise neighborhoods in text LIME with controlled fluent perturbations generated from fixed binary token masks.

## Approach

For each instance, the method samples unique binary masks over tokens. For every mask it generates exactly one text sample: tokens with mask value 1 are preserved verbatim as anchors, and tokens with mask value 0 are infilled. Half of the samples use label-preserving neutral infill and half use boundary infill intended to move the black-box classifier toward a counterfactual class.

The black-box classifier is queried on the generated neighborhood. A weighted linear surrogate is then fit over the binary masks to approximate the classifier's local probability surface. Sample weights use a hybrid proximity kernel: the average of lexical overlap and semantic similarity. The surrogate coefficients become token attributions.

## Main Claims

The primary claim is that controlled fluent neighborhoods produce token attributions that align better with human rationales than deletion-based LIME across sentiment, toxicity, and syntax tasks.

Secondary claims are that the single-mask/single-sample protocol outperforms unconstrained LLM paraphrasing, the method remains black-box, and good performance is achieved with a small generation budget of 20 samples per explanation and one batched LLM call per instance.
