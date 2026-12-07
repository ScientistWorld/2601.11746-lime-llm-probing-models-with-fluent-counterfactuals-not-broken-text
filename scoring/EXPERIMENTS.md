# Experiment Overview

All four experiments are computed from the same run of an explainer on the hidden test. That is 400 scored instances per task plus 150 probe instances, with at most 20 black-box queries per instance. The attributions are fitted by the evaluator from the explainer's queried neighbourhood.

## sst2_sentiment (weight 0.3)

Do the explanations of a sentiment classifier point at the words that carry the sentence's sentiment for human annotators? The rationale is the words whose own crowd-sourced sentiment label (Stanford Sentiment Treebank) matches the sentence polarity. Positive and negative sentences are both included.

## hatexplain_toxicity (weight 0.3)

Do the explanations of a moderation classifier point at the tokens human annotators marked as the reason a post is hate speech or offensive? The rationale is the tokens marked by at least half of the annotators. Normal posts are excluded, as in the paper.

## cola_syntax (weight 0.3)

Do the explanations of an acceptability classifier locate the grammatical error in unacceptable sentences? The sentences are BLiMP minimal pairs across 67 paradigms, standing in for CoLA. The rationale is the tokens that differ from the acceptable twin.

## blackbox_faithfulness (weight 0.1, constraint)

Do the explanations follow the black box, or prior expectations about which words matter? On probe instances the classifier's answers are mixed with a dominant planted trigger word that is not a rationale word. The metric is how far above the other tokens the trigger is ranked. A run whose mean is below 0.9 is scored as failed in every experiment. A method cannot improve the rationale metrics by trading this away.
