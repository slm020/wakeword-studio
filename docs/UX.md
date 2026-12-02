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
