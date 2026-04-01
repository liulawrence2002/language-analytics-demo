export type DemoModelId =
  | "florence-2-large"
  | "snowflake-arctic-xs-grammar-classifier"
  | "xlm-roberta-large"
  | "detr-resnet-50"
  | "bart-large-mnli";

export interface HeroStat {
  value: string;
  label: string;
  detail: string;
}

export interface OverviewCard {
  title: string;
  body: string;
}

export interface WorkflowStep {
  eyebrow: string;
  title: string;
  body: string;
}

export interface TaskHighlight {
  token: string;
  label: string;
  body: string;
}

export interface BenchmarkHighlight {
  metric: string;
  label: string;
  body: string;
}

export interface ResourceLink {
  label: string;
  href: string;
  body: string;
}

export interface ModelSpotlightStat {
  value: string;
  label: string;
}

export interface ModelSpotlight {
  id: DemoModelId;
  title: string;
  provider: string;
  capability: string;
  summary: string;
  demoBlurb: string;
  sourceHref: string;
  docsHref?: string;
  demoHref: string;
  ctaLabel: string;
  stats: ModelSpotlightStat[];
  seededInput?: string;
  seededLabels?: string;
  thresholdDefault?: number;
}

export const FLORENCE_CONTENT = {
  hero: {
    eyebrow: "Prompt-driven vision foundation model",
    title: "Bring Florence-2 context forward, then move through a broader live model lineup.",
    summary:
      "This homepage still leads with the Florence-2-large model card, then extends the same product frame to four additional checkpoints with runnable demos further down the page.",
    primaryCta: {
      label: "Jump to demos",
      href: "#demos",
    },
    secondaryCta: {
      label: "Explore model lineup",
      href: "#models",
    },
  },
  heroStats: [
    {
      value: "0.77B",
      label: "Parameters",
      detail: "Florence-2-large is the 0.77B checkpoint listed on the model card.",
    },
    {
      value: "4K",
      label: "Context Length",
      detail: "The large checkpoint is described as a continued pretrained model with 4K context length.",
    },
    {
      value: "5.4B",
      label: "Annotations",
      detail: "Florence-2 is trained on FLD-5B with 5.4 billion annotations.",
    },
    {
      value: "126M",
      label: "Images",
      detail: "The model card ties FLD-5B to 126 million images.",
    },
  ] satisfies HeroStat[],
  overviewCards: [
    {
      title: "Model context",
      body: "Florence-2-large is presented as an advanced vision foundation model with a unified prompt-based interface for image understanding, localization, and text-heavy tasks.",
    },
    {
      title: "Unified task surface",
      body: "Instead of separate task-specific heads in the product experience, this repo exposes one prompt surface that can move from captioning to OCR to region grounding.",
    },
    {
      title: "Dataset scale",
      body: "The supporting FLD-5B data engine is framed around broad supervision: image-level language, region-text relationships, and text-phrase-region grounding at scale.",
    },
    {
      title: "Repository fit",
      body: "This repo operationalizes that model-card story and then widens into a companion model lineup so visitors can compare different production-ready model surfaces in one landing page.",
    },
  ] satisfies OverviewCard[],
  workflowSteps: [
    {
      eyebrow: "Context",
      title: "Start with the model card, not the widget.",
      body: "Lead with model purpose, task coverage, and benchmark signal so the demos feel grounded in the checkpoints' actual capabilities.",
    },
    {
      eyebrow: "Model lineup",
      title: "Map different model surfaces to different workflows.",
      body: "Florence handles prompt-driven vision, while the companion models cover grammar checks, multilingual fill-mask, object detection, and zero-shot text routing.",
    },
    {
      eyebrow: "Operational output",
      title: "Inspect the response in the same page.",
      body: "The stacked live demos keep runtime behavior close to the surrounding context so visitors can connect the narrative to the payload.",
    },
  ] satisfies WorkflowStep[],
  taskHighlights: [
    {
      token: "<CAPTION>",
      label: "Caption",
      body: "Return a concise natural-language summary for fast scene understanding.",
    },
    {
      token: "<DETAILED_CAPTION>",
      label: "Detailed Caption",
      body: "Push the model toward a richer scene description with more visual specificity.",
    },
    {
      token: "<MORE_DETAILED_CAPTION>",
      label: "More Detailed Caption",
      body: "Generate a longer paragraph-style narrative from the same image input.",
    },
    {
      token: "<OD>",
      label: "Object Detection",
      body: "Emit labeled bounding boxes for the primary entities in view.",
    },
    {
      token: "<DENSE_REGION_CAPTION>",
      label: "Dense Region Caption",
      body: "Associate multiple localized regions with descriptive labels and phrases.",
    },
    {
      token: "<OCR>",
      label: "OCR",
      body: "Read plain text directly from the image without spatial coordinates.",
    },
    {
      token: "<OCR_WITH_REGION>",
      label: "OCR With Region",
      body: "Return text plus quadrilateral coordinates for document-like or signage-heavy images.",
    },
    {
      token: "<CAPTION_TO_PHRASE_GROUNDING>",
      label: "Caption To Phrase Grounding",
      body: "Take an extra caption input and locate the referenced phrases back in the image.",
    },
  ] satisfies TaskHighlight[],
  benchmarkHighlights: [
    {
      metric: "135.6 CIDEr",
      label: "COCO caption test",
      body: "The model card reports this zero-shot captioning score for Florence-2-large.",
    },
    {
      metric: "37.5 mAP",
      label: "COCO detection",
      body: "Zero-shot object detection remains part of the same prompt-driven interface.",
    },
    {
      metric: "84.4 R@1",
      label: "Flickr30k grounding",
      body: "The reported retrieval-grounding performance reinforces the grounding story above the demos.",
    },
    {
      metric: "67.0 Acc",
      label: "RefCOCOg test",
      body: "The model card also reports strong zero-shot referring-expression performance.",
    },
  ] satisfies BenchmarkHighlight[],
  resources: [
    {
      label: "Model card",
      href: "https://huggingface.co/microsoft/Florence-2-large",
      body: "Primary source for checkpoint details, prompt examples, task formats, and benchmark tables.",
    },
    {
      label: "Technical report",
      href: "https://ar5iv.labs.arxiv.org/html/2311.06242",
      body: "Paper describing the unified prompt-based formulation, FLD-5B, and the sequence-to-sequence architecture.",
    },
    {
      label: "Inference notebook",
      href: "https://huggingface.co/microsoft/Florence-2-large/blob/main/sample_inference.ipynb",
      body: "Notebook linked from the model card for example inference and visualization flows.",
    },
  ] satisfies ResourceLink[],
} as const;

export const MODEL_SPOTLIGHTS = [
  {
    id: "florence-2-large",
    title: "Florence-2 Large",
    provider: "Microsoft",
    capability: "Prompt-driven vision",
    summary:
      "A unified prompt interface for captioning, OCR, phrase grounding, and region-level understanding inside one image-first runtime.",
    demoBlurb:
      "Use the documented Florence task registry against the bundled sample or your own image and inspect text, boxes, and OCR regions.",
    sourceHref: "https://huggingface.co/microsoft/Florence-2-large",
    docsHref: "https://huggingface.co/docs/transformers/main/en/model_doc/florence2",
    demoHref: "#demo-florence-2-large",
    ctaLabel: "Run Florence-2",
    stats: [
      { value: "0.77B", label: "Parameters" },
      { value: "4K", label: "Context" },
      { value: "5.4B", label: "Annotations" },
    ],
  },
  {
    id: "snowflake-arctic-xs-grammar-classifier",
    title: "Snowflake Arctic XS Grammar Classifier",
    provider: "agentlans",
    capability: "Grammar classification",
    summary:
      "A compact English classifier for quickly scoring grammar quality in short-form writing and operational copy review flows.",
    demoBlurb:
      "Paste a sentence and score its grammar label live, with the top prediction and confidence surfaced immediately.",
    sourceHref:
      "https://huggingface.co/agentlans/snowflake-arctic-xs-grammar-classifier",
    demoHref: "#demo-snowflake-arctic-xs-grammar-classifier",
    ctaLabel: "Run grammar classifier",
    stats: [
      { value: "22.7M", label: "Parameters" },
      { value: "0.8724", label: "Eval accuracy" },
      { value: "EN", label: "Language" },
    ],
    seededInput: "This release notes is cleaner than the draft we shipped yesterday.",
  },
  {
    id: "xlm-roberta-large",
    title: "XLM-RoBERTa Large",
    provider: "Facebook AI",
    capability: "Multilingual fill-mask",
    summary:
      "A large multilingual masked-language model for token completion, language transfer, and cross-lingual text understanding workflows.",
    demoBlurb:
      "Enter a sentence with exactly one <mask> token and inspect the top multilingual completions with their scores.",
    sourceHref: "https://huggingface.co/FacebookAI/xlm-roberta-large",
    demoHref: "#demo-xlm-roberta-large",
    ctaLabel: "Run XLM-R",
    stats: [
      { value: "0.6B", label: "Parameters" },
      { value: "100", label: "Languages" },
      { value: "2.5TB", label: "Pretraining data" },
    ],
    seededInput: "The capital of France is <mask>.",
  },
  {
    id: "detr-resnet-50",
    title: "DETR ResNet-50",
    provider: "Facebook AI",
    capability: "Object detection",
    summary:
      "An end-to-end detector that replaces hand-designed detection pipelines with transformer set prediction over image regions.",
    demoBlurb:
      "Run object detection on the bundled sample or your own image and tune the confidence threshold live on the page.",
    sourceHref: "https://huggingface.co/facebook/detr-resnet-50",
    docsHref: "https://huggingface.co/docs/transformers/main/en/model_doc/detr",
    demoHref: "#demo-detr-resnet-50",
    ctaLabel: "Run DETR",
    stats: [
      { value: "41.6M", label: "Parameters" },
      { value: "42.0 AP", label: "COCO" },
      { value: "2017", label: "Dataset split" },
    ],
    thresholdDefault: 0.9,
  },
  {
    id: "bart-large-mnli",
    title: "BART Large MNLI",
    provider: "Facebook AI",
    capability: "Zero-shot classification",
    summary:
      "A natural-language-inference model commonly repurposed to rank arbitrary labels against free-form text without task-specific finetuning.",
    demoBlurb:
      "Provide a sequence and a set of candidate labels to rank the best match in a zero-shot classification workflow.",
    sourceHref: "https://huggingface.co/facebook/bart-large-mnli",
    docsHref: "https://huggingface.co/docs/transformers/main/en/model_doc/bart",
    demoHref: "#demo-bart-large-mnli",
    ctaLabel: "Run zero-shot classifier",
    stats: [
      { value: "0.4B", label: "Parameters" },
      { value: "MNLI", label: "Training task" },
      { value: "NLI", label: "Inference surface" },
    ],
    seededInput:
      "The operations team needs a faster way to triage multilingual product support tickets.",
    seededLabels: "operations, support, finance, legal, product",
  },
] satisfies ModelSpotlight[];
