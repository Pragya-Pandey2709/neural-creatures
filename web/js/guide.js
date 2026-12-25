// Page guides: the guided tour for each page (steps spotlight the real
// controls) and the live caption under the Creatures canvas. Which tour runs
// is chosen by <body data-tour="creatures|breed|compare">.
import { setupTour } from './tour.js';

const ml = (s) => `<p class="ml">${s}</p>`;
const tryIt = (s) => `<p class="try"><strong>Try:</strong> ${s}</p>`;
const p = (s) => `<p>${s}</p>`;

const TOURS = {
  creatures: [
    { target: '#stage', title: 'This creature is computed, not drawn',
      body: p('It grew from a single cell, right now, in your browser.')
        + ml('Every cell runs the same tiny neural network (about 17,000 weights) on your GPU. A cell only sees its 8 neighbours and decides how to change its own 16 numbers. Nobody stored a picture of the animal: the body emerges from those local decisions, like an embryo.')
        + tryIt('watch it grow for a few seconds.') },
    { target: '#stage', title: 'Hurt it, and it heals',
      body: ml('During training, half-grown creatures were wounded again and again, so the network learned to repair the body, not just to build it once. Straight cuts like the ones you can make here were never in training.')
        + tryIt('drag across the body to cut it, then watch it regrow. Shift-click (or long-press) plants a new seed.') },
    { target: '#speciesSel', title: 'One network, four animals',
      body: ml('Each species is just 8 learned numbers, its <em>genome</em>, which every cell reads alongside what it senses. The network is the same for all four.')
        + tryIt('pick another species, then press <em>New seed</em>.') },
    { target: 'fieldset[aria-label=Tool]', title: 'Tools: injure, poison, feed, inspect',
      body: p('<strong>Toxin</strong> and <strong>Growth factor</strong> disturb the hidden chemical signals cells share, without touching what you see, so any effect comes from how the network reacts.')
        + ml('<strong>Inspect cell</strong> shows one cell\'s 16 numbers, the activity of its hidden units, and the change its copy of the network is proposing.')
        + tryIt('choose Inspect cell and click on the creature.') },
    { target: 'fieldset[aria-label=View]', title: 'See the invisible chemistry',
      body: p('<strong>Life field</strong> shows each cell\'s "alive" value. <strong>Morphogens</strong> shows three of the 12 hidden channels.')
        + ml('Nobody told the network what the hidden channels mean. It invented its own signals, like Turing\'s morphogens, so cells can tell where they are in the body.')
        + tryIt('switch to Morphogens, then cut the creature and watch the signals re-form.') },
    { target: 'label:has(#rewind)', title: 'Control time',
      body: p('Pause, single-step, change the speed, or drag <strong>Rewind</strong> to go back up to 600 steps (kept on the GPU) and replay from there.')
        + tryIt('cut the creature, then rewind to before the wound.') },
    { target: '#aboutBtn', title: 'Want the science?',
      body: p('<strong>About the science</strong> explains the ideas, with sources. The other tabs let you <strong>breed</strong> creatures and compare cells that <strong>learn while they live</strong> with cells that don\'t.')
        + p('Press <strong>?</strong> at the top any time to replay this tour.') },
  ],
  breed: [
    { target: '#dishes', title: 'Six dishes, one network',
      body: p('Each dish grows a creature from one cell.')
        + ml('All six run the same trained neural network. The only difference is each creature\'s <em>genome</em>: 8 numbers every cell reads. Change the genome and the same rule builds a different body.')
        + p('The first generation is the 4 trained species plus 2 hybrids.') },
    { target: '#dishes', title: 'Pick two parents',
      body: tryIt('click two dishes. A pink ring marks each parent.') + p('One selected dish can also be mutated on its own.') },
    { target: '#breed', title: 'Breed them',
      body: ml('Each child takes each of its 8 genes from one parent at random (crossover), then every gene gets a small random nudge (mutation). The network\'s weights never change: evolution only searches genome space.')
        + p('The two parents are kept, and the other four dishes are replaced by their children.') },
    { target: 'label:has(#sigma)', title: 'How big are the mutations?',
      body: p('σ is the size of the random nudge per gene. Small values give children close to their parents. Large values explore strange new bodies, some of which fall apart.')
        + tryIt('set σ to 0.4 and breed a few times.') },
    { target: 'fieldset.seg', title: 'Let evolution run on its own',
      body: ml('Auto-evolution grows every creature for 200 steps, scores it on the trait you pick, and makes the best two the parents of the next generation. That is selection, just as in nature.')
        + tryIt('pick a trait and start auto-evolution. The chart below tracks the best score per generation.')
        + p('Fun fact: selecting for size breeds tumour-like overgrowth.') },
    { target: '.tree-panel', title: 'The family tree',
      body: p('One row per generation. Lines join each creature to its parents, and each node has the creature\'s own body colour.')
        + p('Press <strong>?</strong> at the top any time to replay this tour.') },
  ],
  compare: [
    { target: '.pair', title: 'Two axolotls, one difference',
      body: p('Both run the same kind of network, trained the same way on the same shape.')
        + ml('On the <strong>left</strong>, every cell also has 256 <em>plastic synapses</em> whose weights adapt live while the cell lives, under a learned Hebbian rule ("cells that fire together wire together"). On the <strong>right</strong>, the same synapses are frozen.')
        + p('Both update on the same random schedule, so differences come from plasticity.') },
    { target: '#woundHalf', title: 'Wound them both',
      body: p('Each button applies the same wound to both creatures. None of these shapes were used in training; training only used round wounds.')
        + tryIt('press <em>Amputate lower half</em> and watch which one heals better. You can also drag on either creature.') },
    { target: 'figcaption:has(#plastAct)', title: 'Watch the synapses rewire',
      body: ml('This number is how fast the left creature\'s synapses are changing. It jumps after a wound, as the cells adapt.')
        + tryIt('wound the creatures and watch this value rise, then settle.') },
    { target: '#variant', title: 'A second learning rule',
      body: p('<strong>Hebbian + learned decay</strong> adds a homeostatic "forgetting" term so the synapses can\'t grow forever.')
        + tryIt('switch to it and let the simulation run past step 1,000.') },
    { target: '.curves', title: 'What we measured',
      body: p('These curves are measured offline on 64 creatures per wound, not live.')
        + ml('Honest result: plasticity did <em>not</em> help. The static cells healed lost lower halves more often (81% vs 56%). The plastic synapses keep strengthening until most hit their limit, and the body degrades after about 1,000 steps.')
        + p('Press <strong>?</strong> at the top any time to replay this tour.') },
  ],
};

const CAPTIONS = [
  '<strong>Creature view.</strong> Every cell runs the same tiny neural network on your GPU; the colour is what the cells chose to show. Drag to cut it and watch it regrow.',
  '<strong>Life field.</strong> Brightness is each cell\'s "alive" value. A cell counts as alive above 0.1; cells with no living neighbour are cleared.',
  '<strong>Morphogens.</strong> Three of the 12 hidden channels, in magenta, cyan and yellow: chemical signals the network invented so cells know where they are. Lines are equal-concentration contours.',
];

const id = document.body.dataset.tour;
if (TOURS[id]) {
  const btn = document.createElement('button');
  btn.type = 'button';
  btn.className = 'ghost tour-btn';
  btn.textContent = '?';
  btn.title = 'Replay the guided tour';
  btn.setAttribute('aria-label', 'Replay the guided tour of this page');
  document.querySelector('.site-nav')?.append(btn);
  setupTour(id, TOURS[id], { button: btn, delay: 1200 });
}

const cap = document.getElementById('viewCaption');
if (cap) {
  const set = (m) => { cap.innerHTML = CAPTIONS[m] ?? CAPTIONS[0]; };
  set(+(document.querySelector('input[name=mode]:checked')?.value ?? 0));
  document.addEventListener('nc:mode', (e) => set(e.detail));
}
