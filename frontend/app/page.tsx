import { FLORENCE_CONTENT, MODEL_SPOTLIGHTS } from "./florence-content";
import LiveDemoStack from "./live-demo-stack";

const DEFAULT_API_BASE_URL = "http://localhost:8001";

export default function Page() {
  const apiBaseUrl =
    process.env.NEXT_PUBLIC_API_BASE_URL ?? DEFAULT_API_BASE_URL;

  return (
    <div className="landing-shell" id="top">
      <header className="landing-header">
        <a className="landing-brand" href="#top">
          <span className="landing-brand-mark">F2+</span>
          <span className="landing-brand-copy">
            Florence-2 large
            <small>Model-card-first multi-model demos</small>
          </span>
        </a>

        <nav className="landing-nav" aria-label="Section navigation">
          <a href="#overview">Overview</a>
          <a href="#tasks">Tasks</a>
          <a href="#benchmarks">Benchmarks</a>
          <a href="#models">Models</a>
          <a href="#demos">Demos</a>
        </nav>

        <a className="landing-header-cta" href="#demos">
          Run the lineup
        </a>
      </header>

      <main className="landing-main">
        <section className="hero-section">
          <div className="hero-copy">
            <p className="section-kicker">{FLORENCE_CONTENT.hero.eyebrow}</p>
            <h1>{FLORENCE_CONTENT.hero.title}</h1>
            <p className="hero-summary">{FLORENCE_CONTENT.hero.summary}</p>

            <div className="hero-actions">
              <a
                className="hero-action hero-action-primary"
                href={FLORENCE_CONTENT.hero.primaryCta.href}
              >
                {FLORENCE_CONTENT.hero.primaryCta.label}
              </a>
              <a
                className="hero-action hero-action-secondary"
                href={FLORENCE_CONTENT.hero.secondaryCta.href}
              >
                {FLORENCE_CONTENT.hero.secondaryCta.label}
              </a>
            </div>

            <dl className="hero-stats-grid">
              {FLORENCE_CONTENT.heroStats.map((stat) => (
                <div className="hero-stat-card" key={stat.label}>
                  <dt>{stat.label}</dt>
                  <dd>{stat.value}</dd>
                  <p>{stat.detail}</p>
                </div>
              ))}
            </dl>
          </div>

          <div className="hero-signal-panel">
            <div className="hero-signal-frame">
              <p className="section-kicker">From context to workflow</p>
              <h2>One lead checkpoint. Four companion models. One landing page.</h2>
              <p>
                Florence-2 still anchors the repo story first. Lower on the
                page, four companion checkpoints expand that story into
                grammar, multilingual text completion, detection, and zero-shot
                routing demos.
              </p>
            </div>

            <div className="hero-signal-list">
              {FLORENCE_CONTENT.workflowSteps.map((step) => (
                <article className="signal-step" key={step.title}>
                  <span>{step.eyebrow}</span>
                  <strong>{step.title}</strong>
                  <p>{step.body}</p>
                </article>
              ))}
            </div>
          </div>
        </section>

        <section className="section-block" id="overview">
          <div className="section-heading">
            <p className="section-kicker">Overview</p>
            <h2>Repository context comes first.</h2>
            <p>
              Instead of dropping straight into controls, the homepage now
              frames what Florence-2-large is, why this repo exists, and how
              the prompt-driven interface maps to real outputs.
            </p>
          </div>

          <div className="overview-grid">
            {FLORENCE_CONTENT.overviewCards.map((card) => (
              <article className="overview-card" key={card.title}>
                <h3>{card.title}</h3>
                <p>{card.body}</p>
              </article>
            ))}
          </div>
        </section>

        <section className="section-band">
          <div className="section-heading section-heading-tight">
            <p className="section-kicker">Workflow</p>
            <h2>Context, prompt, payload.</h2>
          </div>

          <div className="workflow-grid">
            {FLORENCE_CONTENT.workflowSteps.map((step) => (
              <article className="workflow-card" key={step.title}>
                <span>{step.eyebrow}</span>
                <h3>{step.title}</h3>
                <p>{step.body}</p>
              </article>
            ))}
          </div>
        </section>

        <section className="section-block" id="tasks">
          <div className="section-heading">
            <p className="section-kicker">Task surface</p>
            <h2>Documented prompts that drive the demo below.</h2>
            <p>
              These are the Florence-2 task tokens highlighted on the model
              card and carried into the interactive runtime in this repo.
            </p>
          </div>

          <div className="task-showcase-grid">
            {FLORENCE_CONTENT.taskHighlights.map((task) => (
              <article className="task-showcase-card" key={task.token}>
                <code>{task.token}</code>
                <h3>{task.label}</h3>
                <p>{task.body}</p>
              </article>
            ))}
          </div>
        </section>

        <section className="section-block" id="benchmarks">
          <div className="section-heading">
            <p className="section-kicker">Benchmarks</p>
            <h2>Proof points from the Florence-2 model card.</h2>
            <p>
              The objective here is not just to show a UI. It is to connect the
              demo to published capability signals from the same checkpoint
              family.
            </p>
          </div>

          <div className="benchmark-grid">
            {FLORENCE_CONTENT.benchmarkHighlights.map((benchmark) => (
              <article className="benchmark-card" key={benchmark.label}>
                <span>{benchmark.label}</span>
                <strong>{benchmark.metric}</strong>
                <p>{benchmark.body}</p>
              </article>
            ))}
          </div>
        </section>

        <section className="section-block resources-block">
          <div className="section-heading">
            <p className="section-kicker">Resources</p>
            <h2>Primary sources behind the repo context.</h2>
            <p>
              The sections above are curated from the checkpoint&apos;s model card
              and linked technical materials, then translated into a product
              page that leads naturally into the live runtime.
            </p>
          </div>

          <div className="resource-grid">
            {FLORENCE_CONTENT.resources.map((resource) => (
              <a
                className="resource-card"
                href={resource.href}
                key={resource.label}
                rel="noreferrer"
                target="_blank"
              >
                <span>{resource.label}</span>
                <strong>{resource.label}</strong>
                <p>{resource.body}</p>
                <em>Open source</em>
              </a>
            ))}
          </div>
        </section>

        <section className="section-block" id="models">
          <div className="section-heading">
            <p className="section-kicker">Model lineup</p>
            <h2>Four additional checkpoints, highlighted before the demos begin.</h2>
            <p>
              Florence-2 remains the hero model, but the same landing-page
              format now widens into a companion lineup so visitors can compare
              multiple inference surfaces in one place.
            </p>
          </div>

          <div className="model-lineup-grid">
            {MODEL_SPOTLIGHTS.slice(1).map((model) => (
              <article className="model-lineup-card" key={model.id}>
                <div className="model-lineup-meta">
                  <span>{model.provider}</span>
                  <strong>{model.title}</strong>
                  <p>{model.summary}</p>
                </div>

                <div className="model-lineup-stats">
                  {model.stats.map((stat) => (
                    <div className="model-lineup-stat" key={`${model.id}-${stat.label}`}>
                      <span>{stat.label}</span>
                      <strong>{stat.value}</strong>
                    </div>
                  ))}
                </div>

                <div className="model-lineup-links">
                  <a href={model.sourceHref} rel="noreferrer" target="_blank">
                    Model card
                  </a>
                  <a href={model.demoHref}>{model.ctaLabel}</a>
                </div>
              </article>
            ))}
          </div>
        </section>

        <section className="section-block demo-block" id="demos">
          <div className="section-heading">
            <p className="section-kicker">Live demos</p>
            <h2>Run each model without leaving the page.</h2>
            <p>
              The Florence workbench stays first, then four model-specific
              demos follow with their own controls, outputs, and runtime
              status.
            </p>
          </div>

          <LiveDemoStack apiBaseUrl={apiBaseUrl} />
        </section>
      </main>
    </div>
  );
}
