


## What can I see from confusion matrices?
- The models confuse models from the same provider (except GLM and Anthropic models)


So there are two types of errors:
1. Inter-Provider errors
2. Intra-Provider errors

How do we fix each of them?
1. Make a model that is good at predicting each provider
2. Make a model that is good at predicting each model provider


# Efficiency constraints
Instead of creating a model that is good at predicting each provider and each model provider, we could use the easiest models to predict and use there the models that already work. Especially if they have a high prediction rate against the validation set. 


## 1. Inter-Provider errors - Router
<Inte r-provider precision and recall.png>
- Gemini has good recall and good precision
- ChatGPT has good recall and good precision
- Claude's recall and precision is decent

All the above look fairly balanced

- Qwen 3.8 feels a bit indecisive (Maybe not worth to do a separate model for this)

Weird cases

- GLM has a poor fit. It looks like the TF-IDF logit baseline performs the same as the encoders
- Kimi is in the same boat as GLM

### While I wait for first results of LoRA...

If the models that still keep getting confused are the same (Claude vs GLM are wrongly predicted with the other),
then lets make a simple model that differentiates both. 

**Recommendations from Claude convo**
How to check it cheaply before building it:

Using your existing predictions, take the passages where the provider is correct and compute model-level accuracy within each provider. That is the number a specialist has to beat.
Train one specialist on the provider with the most sibling errors (GPT or Gemini) and compare its accuracy on the same passages. If it doesn't clearly win there, the two-stage pipeline isn't worth building.
One related option is a single encoder with two heads, one for the provider and one for the model, trained jointly. It's often as good as a pipeline, it's simpler, and it avoids sending passages to the wrong specialist.


