# Why the interface works the way it does

Wakeword Studio is meant for people who have never trained a wake word. The first version was seven tabs of
settings and was not usable without reading the manual. The current interface follows these ideas:

- **One task per screen, one primary button.** A wizard suits a long, unfamiliar process; users in a wizard are
  focused on finishing and don't read side text, so each step has a short heading and one action
  ([Windows wizard guidelines](https://learn.microsoft.com/en-ie/Windows/Win32/uxguide/win-wizards),
  [Visa wizard pattern](https://design.visa.com/patterns/wizard),
  [Eleken](https://www.eleken.co/blog-posts/wizard-ui-pattern-explained)).
- **A stepper shows progress and completed steps**, and later steps stay locked until the earlier ones are done.
- **Progressive disclosure.** Settings that only experts need are under "Advanced"
  ([NN/g](https://nngroup.com/articles/progressive-disclosure/)).
- **Empty states teach**: the first screen asks one question and says what will happen; every empty step says what
  to do next ([NN/g](https://nngroup.com/articles/empty-state-interface-design),
  [Smashing](https://smashingmagazine.com/2017/02/user-onboarding-empty-states-mobile-apps)).
- **Recording copies voice-assistant enrolment** ("say it a few times"): a big prompt, a progress bar, and each
  clip saved when you stop talking ([Apple, Personalized Hey Siri](https://machinelearning.apple.com/research/personalized-hey-siri)).
- **The app opens on the step you're really at**, worked out from the files on disk, and long jobs run in the
  background so closing the page doesn't lose anything.
- **Results are in plain words** ("woke 9 out of 10 times, one false wake-up every 5 hours"), not tables of cutoffs.

## What Apple's best products teach (rules we hold ourselves to)

- **Clarity, deference, depth.** The interface helps you understand and use the content and never competes with
  it ([HIG design principles](https://developer.apple.com/design/human-interface-guidelines/design-principles.md)).
  The prompt you have to say is the biggest thing on screen; everything else is quiet.
- **Understand it by using it.** Onboarding should be fast, fun and optional; people should be able to learn the
  app by doing, with safe interactive tries and tips placed in context
  ([HIG onboarding](https://developer.apple.com/design/human-interface-guidelines/onboarding.md)).
- **Ask for permissions at the moment they're needed**, never up front (same page).
- **The fast path is the default; the manual path is the fallback.** AirPods pairing is triggered by physical
  closeness, so you never search for a device or open settings; a manual route exists only if the animation
  doesn't appear ([Apple accessory pairing spec](https://developer.apple.com/download/files/Accessory-Proximity-Triggered-Pairing-Specification.pdf),
  [AirPods support](https://support.apple.com/guide/airpods/dev7c85810f2/26/web)).
- **One tap hides a lot of work.** The user sees one button; the system does detection, identity and set-up
  behind it. Our equivalent: one "Start" that listens, detects, saves and advances by itself.
- **Hardware and software designed together** means nothing is left for the user to reconcile; we choose
  settings (sensitivity, accents, near-misses) for them and keep the knobs under Advanced.
