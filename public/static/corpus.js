// Multimodal knowledge base: text passages, images, tables, audio transcripts.
// Domain: space exploration (images are NASA / public-domain sources).
const CORPUS = [
  // ───────────────────────── TEXT ─────────────────────────
  { id: 't_curiosity', modality: 'text', title: 'Curiosity Rover (Mars Science Laboratory)', source: 'Mission brief',
    text: 'NASA\'s Curiosity rover landed in Gale Crater on Mars on August 6, 2012, using a rocket-powered sky crane. The car-sized rover has a mass of about 899 kg and is powered by a radioisotope thermoelectric generator (MMRTG). Its primary goal is to assess whether Mars ever had environmental conditions able to support microbial life. Curiosity has been climbing Mount Sharp (Aeolis Mons), studying layered sedimentary rock that records the planet\'s watery past. It regularly takes self-portraits stitched from dozens of images captured by the camera on its robotic arm.' },
  { id: 't_perseverance', modality: 'text', title: 'Perseverance and Ingenuity', source: 'Mission brief',
    text: 'Perseverance landed in Jezero Crater on February 18, 2021, a former river delta chosen for its potential to preserve signs of ancient life. The rover collects and seals rock cores in sample tubes for a future Mars Sample Return campaign. It carried the Ingenuity helicopter, which on April 19, 2021 performed the first powered, controlled flight of an aircraft on another planet. Ingenuity was designed for five test flights but completed 72 flights before rotor damage ended its mission in January 2024.' },
  { id: 't_juno', modality: 'text', title: 'Juno at Jupiter', source: 'Mission brief',
    text: 'The Juno spacecraft launched on August 5, 2011 and entered orbit around Jupiter on July 4, 2016. Juno is solar powered, with three large solar arrays, and flies a highly elliptical polar orbit that minimizes exposure to Jupiter\'s intense radiation belts. Its microwave radiometer revealed that the Great Red Spot extends roughly 500 km deep into the atmosphere. Juno\'s JunoCam has returned striking color images of Jupiter\'s turbulent cloud bands and polar cyclones.' },
  { id: 't_grs', modality: 'text', title: 'The Great Red Spot', source: 'Encyclopedia entry',
    text: 'The Great Red Spot is a giant anticyclonic storm in Jupiter\'s southern hemisphere, wider than planet Earth. It has been observed continuously since at least the 1830s and possibly since the 1660s. The storm has been shrinking: measurements in 2017 put its width at about 16,350 km, compared with roughly 40,000 km in the late 1800s. Its reddish-orange color is thought to come from chemicals broken apart by solar ultraviolet light.' },
  { id: 't_cassini', modality: 'text', title: 'Cassini–Huygens', source: 'Mission brief',
    text: 'Cassini–Huygens launched in October 1997 and arrived at Saturn in 2004. The European Huygens probe landed on Titan on January 14, 2005, the most distant landing ever made. In 2017 Cassini began its Grand Finale, diving 22 times through the gap between Saturn and its rings. The mission ended on September 15, 2017, when Cassini was deliberately plunged into Saturn\'s atmosphere to avoid contaminating potentially habitable moons like Enceladus and Titan.' },
  { id: 't_rings', modality: 'text', title: 'Saturn\'s Rings', source: 'Encyclopedia entry',
    text: 'Saturn\'s rings are made mostly of water ice particles ranging from tiny grains to boulders. The main rings span about 282,000 km yet are often only about 10 meters thick. Mass measurements from Cassini\'s Grand Finale suggest the rings are relatively young, perhaps only 10 to 100 million years old, much younger than Saturn itself. The rings are slowly raining material onto the planet.' },
  { id: 't_hubble', modality: 'text', title: 'Hubble Space Telescope', source: 'Mission brief',
    text: 'The Hubble Space Telescope was launched on April 24, 1990 aboard Space Shuttle Discovery (STS-31). Its 2.4-meter primary mirror suffered from spherical aberration, which was corrected during the first servicing mission in December 1993. In 1995 Hubble captured the iconic Pillars of Creation, towering columns of cold gas and dust in the Eagle Nebula (M16) where new stars are forming. The image was re-taken in higher definition in 2014.' },
  { id: 't_jwst', modality: 'text', title: 'James Webb Space Telescope', source: 'Mission brief',
    text: 'The James Webb Space Telescope launched on December 25, 2021 on an Ariane 5 rocket from Kourou, French Guiana. Its 6.5-meter primary mirror is made of 18 hexagonal beryllium segments coated with a thin layer of gold, which reflects infrared light efficiently. Webb orbits the Sun–Earth L2 point about 1.5 million km from Earth, shielded by a five-layer sunshield about the size of a tennis court. Webb observes mainly in the infrared, letting it see the earliest galaxies.' },
  { id: 't_apollo11', modality: 'text', title: 'Apollo 11', source: 'Mission brief',
    text: 'Apollo 11 launched on July 16, 1969. On July 20, 1969 the lunar module Eagle landed in the Sea of Tranquility with Neil Armstrong and Buzz Aldrin aboard, while Michael Collins remained in lunar orbit in Columbia. The moonwalk lasted about two and a half hours, and the crew collected 21.5 kg of lunar samples. Most photographs of an astronaut on the Moon from Apollo 11 show Aldrin, because Armstrong carried the camera.' },
  { id: 't_iss', modality: 'text', title: 'International Space Station', source: 'Mission brief',
    text: 'The first ISS module, Zarya, launched in November 1998, and the station has been continuously crewed since November 2, 2000. The ISS orbits at an altitude of about 400 km, circling Earth roughly every 90 minutes, or about 16 times a day. It spans about 109 meters, roughly the size of a football field, and has a mass of about 420,000 kg. Its large solar arrays generate power for the laboratory modules.' },
  { id: 't_newhorizons', modality: 'text', title: 'New Horizons at Pluto', source: 'Mission brief',
    text: 'New Horizons launched on January 19, 2006 and flew past Pluto on July 14, 2015. Its images revealed a bright heart-shaped region named Tombaugh Regio. The western lobe of the heart, Sputnik Planitia, is a vast basin filled with flowing nitrogen ice glaciers. On January 1, 2019 New Horizons flew past Arrokoth, the most distant object ever explored up close.' },
  { id: 't_bluemarble', modality: 'text', title: 'The Blue Marble Photograph', source: 'Encyclopedia entry',
    text: 'The Blue Marble photograph was taken on December 7, 1972 by the crew of Apollo 17 at a distance of about 29,000 km from Earth. It shows a fully lit Earth with Africa, the Arabian Peninsula and the Antarctic ice cap visible. It is one of the most reproduced images in human history and became a symbol of the environmental movement.' },
  { id: 't_solar', modality: 'text', title: 'Solar Flares and the Solar Dynamics Observatory', source: 'Encyclopedia entry',
    text: 'Solar flares are intense bursts of radiation from the release of magnetic energy near sunspots. Flares are classified by X-ray brightness into A, B, C, M and X classes, each ten times stronger than the previous; X-class flares are the most powerful. NASA\'s Solar Dynamics Observatory (SDO), launched on February 11, 2010, images the Sun in multiple extreme ultraviolet wavelengths. In May 2024 a series of X-class flares and eruptions produced the strongest geomagnetic storm in two decades, a G5 event.' },
  { id: 't_artemis', modality: 'text', title: 'Artemis Program', source: 'Mission brief',
    text: 'NASA\'s Artemis program aims to return humans to the Moon. Artemis I, an uncrewed test of the Space Launch System rocket and the Orion spacecraft, launched on November 16, 2022 and orbited the Moon before splashing down. Artemis II is planned as a crewed lunar flyby, and later missions aim to land astronauts near the lunar south pole, where water ice may exist in permanently shadowed craters.' },

  // ───────────────────────── IMAGES ─────────────────────────
  { id: 'i_mars', modality: 'image', title: 'Curiosity selfie at Mont Mercou', src: '/static/img/mars.jpg', source: 'NASA/JPL-Caltech/MSSS',
    caption: 'Self-portrait of the Curiosity rover on the reddish dusty surface of Mars, with a layered rock cliff behind it.',
    concepts: { rover: 1, mars: 1, selfie: .9, machine: .8, rock: .8, dust: .7, red: .7, orange: .6, desert: .6, wheels: .6, surface: .7, cliff: .5, robot: .8 } },
  { id: 'i_jupiter', modality: 'image', title: 'Jupiter\'s Great Red Spot (JunoCam)', src: '/static/img/jupiter.jpg', source: 'NASA/JPL-Caltech/SwRI/MSSS',
    caption: 'Enhanced-color view of Jupiter\'s Great Red Spot, a swirling oval storm among turbulent orange and white cloud bands.',
    concepts: { jupiter: 1, storm: 1, planet: .8, gasgiant: .9, clouds: .9, swirl: .9, red: .8, orange: .8, oval: .7, atmosphere: .8, bands: .7 } },
  { id: 'i_saturn', modality: 'image', title: 'Saturn and its rings (Cassini)', src: '/static/img/saturn.jpg', source: 'NASA/JPL-Caltech/Space Science Institute',
    caption: 'Saturn seen by Cassini with its broad, bright ring system casting shadows on the pale golden planet.',
    concepts: { saturn: 1, rings: 1, planet: .9, gasgiant: .8, ice: .5, gold: .4, shadow: .5, space: .6, dark: .5 } },
  { id: 'i_pillars', modality: 'image', title: 'Pillars of Creation (Hubble)', src: '/static/img/pillars.jpg', source: 'NASA/ESA/Hubble Heritage Team',
    caption: 'Towering columns of interstellar gas and dust in the Eagle Nebula, glowing in green, brown and blue, where new stars are being born.',
    concepts: { nebula: 1, columns: 1, gas: .9, dust: .8, stars: .8, starformation: 1, cloud: .5, green: .6, brown: .5, deepspace: .9, telescope: .4 } },
  { id: 'i_jwst', modality: 'image', title: 'Webb\'s golden primary mirror', src: '/static/img/jwst.jpg', source: 'NASA/Chris Gunn',
    caption: 'The James Webb Space Telescope\'s honeycomb of hexagonal gold-coated mirror segments in a clean room, with engineers for scale.',
    concepts: { telescope: 1, mirror: 1, gold: 1, hexagon: .9, segments: .8, machine: .6, engineers: .5, cleanroom: .6, people: .4, honeycomb: .8 } },
  { id: 'i_aldrin', modality: 'image', title: 'Buzz Aldrin on the Moon', src: '/static/img/aldrin.jpg', source: 'NASA/Neil Armstrong',
    caption: 'Astronaut Buzz Aldrin standing on the grey lunar surface in a white spacesuit, with Neil Armstrong reflected in his gold visor.',
    concepts: { astronaut: 1, moon: 1, spacesuit: 1, person: .9, visor: .8, reflection: .7, grey: .7, surface: .7, apollo: .8, footprints: .5, black: .5 } },
  { id: 'i_iss', modality: 'image', title: 'Space Station over Earth', src: '/static/img/iss.jpg', source: 'NASA',
    caption: 'The International Space Station with its large solar panel arrays, photographed in orbit above the blue Earth and its clouds.',
    concepts: { station: 1, solarpanels: 1, orbit: .9, earth: .7, blue: .6, clouds: .5, machine: .8, spacecraft: .9, space: .6, horizon: .5 } },
  { id: 'i_pluto', modality: 'image', title: 'Pluto\'s heart (New Horizons)', src: '/static/img/pluto.jpg', source: 'NASA/JHUAPL/SwRI',
    caption: 'Pluto in enhanced color showing the large bright heart-shaped plain of Tombaugh Regio against a darker reddish-brown terrain.',
    concepts: { pluto: 1, heart: 1, dwarfplanet: 1, ice: .8, planet: .5, brown: .6, cream: .5, sphere: .7, plain: .6, red: .4 } },
  { id: 'i_earth', modality: 'image', title: 'The Blue Marble (Apollo 17)', src: '/static/img/earth.jpg', source: 'NASA/Apollo 17 crew',
    caption: 'Full disk of Earth from space showing Africa, blue oceans, swirling white clouds and the Antarctic ice cap.',
    concepts: { earth: 1, globe: 1, ocean: .9, blue: .9, clouds: .8, continents: .8, africa: .7, sphere: .8, ice: .4, white: .5 } },
  { id: 'i_sun', modality: 'image', title: 'Strong solar flare (SDO)', src: '/static/img/sun.jpg', source: 'NASA/SDO',
    caption: 'The Sun in extreme ultraviolet light with a bright flash of a strong solar flare erupting from an active region.',
    concepts: { sun: 1, flare: 1, plasma: .9, star: .7, bright: .8, ultraviolet: .8, eruption: .8, magnetic: .6, sphere: .6, gold: .4, orange: .4 } },

  // ───────────────────────── TABLES ─────────────────────────
  { id: 'b_planets', modality: 'table', title: 'Planetary Fact Sheet', source: 'NASA Planetary Fact Sheet (rounded)',
    columns: ['Body', 'Diameter (km)', 'Known moons', 'Day length (h)', 'Distance from Sun (AU)'],
    rows: [
      ['Mercury', 4879, 0, 4222.6, 0.39], ['Venus', 12104, 0, 2802.0, 0.72], ['Earth', 12756, 1, 24.0, 1.00],
      ['Mars', 6792, 2, 24.7, 1.52], ['Jupiter', 142984, 95, 9.9, 5.20], ['Saturn', 120536, 146, 10.7, 9.54],
      ['Uranus', 51118, 28, 17.2, 19.19], ['Neptune', 49528, 16, 16.1, 30.07], ['Pluto', 2376, 5, 153.3, 39.48]
    ], caption: 'Physical and orbital properties of the planets and Pluto, including diameter, number of known moons, length of day and distance from the Sun.' },
  { id: 'b_telescopes', modality: 'table', title: 'Space Telescope Comparison', source: 'Agency mission pages',
    columns: ['Telescope', 'Launch year', 'Primary mirror (m)', 'Wavelengths', 'Orbit'],
    rows: [
      ['Hubble', 1990, 2.4, 'UV / visible / near-IR', 'Low Earth orbit (~540 km)'],
      ['Spitzer', 2003, 0.85, 'Infrared', 'Earth-trailing heliocentric'],
      ['Chandra', 1999, 1.2, 'X-ray', 'High elliptical Earth orbit'],
      ['James Webb', 2021, 6.5, 'Near / mid infrared', 'Sun–Earth L2 (~1.5 million km)']
    ], caption: 'Comparison of major space telescopes: launch year, primary mirror diameter, observed wavelengths and orbit.' },
  { id: 'b_mars', modality: 'table', title: 'Mars Surface Missions', source: 'NASA Mars Exploration Program',
    columns: ['Mission', 'Landing year', 'Landing site', 'Mass (kg)', 'Status'],
    rows: [
      ['Viking 1', 1976, 'Chryse Planitia', 572, 'Ended 1982'], ['Mars Pathfinder', 1997, 'Ares Vallis', 264, 'Ended 1997'],
      ['Spirit', 2004, 'Gusev Crater', 185, 'Ended 2010'], ['Opportunity', 2004, 'Meridiani Planum', 185, 'Ended 2018'],
      ['Curiosity', 2012, 'Gale Crater', 899, 'Active'], ['InSight', 2018, 'Elysium Planitia', 358, 'Ended 2022'],
      ['Perseverance', 2021, 'Jezero Crater', 1025, 'Active']
    ], caption: 'NASA Mars landers and rovers with landing year, landing site, mass and current status (active or ended).' },
  { id: 'b_outer', modality: 'table', title: 'Outer Planet Missions', source: 'NASA mission archives',
    columns: ['Mission', 'Launch year', 'Primary target', 'Arrival / flyby', 'Mission type'],
    rows: [
      ['Pioneer 10', 1972, 'Jupiter', 1973, 'Flyby'], ['Voyager 1', 1977, 'Jupiter, Saturn', 1979, 'Flyby'],
      ['Voyager 2', 1977, 'All four giant planets', 1979, 'Flyby'], ['Galileo', 1989, 'Jupiter', 1995, 'Orbiter + probe'],
      ['Cassini–Huygens', 1997, 'Saturn', 2004, 'Orbiter + lander'], ['New Horizons', 2006, 'Pluto', 2015, 'Flyby'],
      ['Juno', 2011, 'Jupiter', 2016, 'Polar orbiter']
    ], caption: 'Missions to the outer solar system with launch year, target, arrival or flyby year and mission type.' },

  // ───────────────────────── AUDIO (transcribed) ─────────────────────────
  { id: 'a_apollo', modality: 'audio', title: 'Apollo 11 landing & first step (air-to-ground)', source: 'NASA Apollo 11 audio', duration: 42,
    segments: [
      { t: 0, speaker: 'Aldrin', text: 'Forty feet, down two and a half. Picking up some dust.' },
      { t: 9, speaker: 'Armstrong', text: 'Houston, Tranquility Base here. The Eagle has landed.' },
      { t: 15, speaker: 'CAPCOM (Duke)', text: 'Roger, Tranquility, we copy you on the ground. You got a bunch of guys about to turn blue. We\'re breathing again.' },
      { t: 30, speaker: 'Armstrong', text: 'That\'s one small step for man, one giant leap for mankind.' }
    ] },
  { id: 'a_perseverance', modality: 'audio', title: 'Perseverance touchdown — mission control', source: 'NASA/JPL live broadcast', duration: 28,
    segments: [
      { t: 0, speaker: 'Swati Mohan', text: 'Sky crane has started. Nominal descent rate.' },
      { t: 12, speaker: 'Swati Mohan', text: 'Touchdown confirmed. Perseverance safely on the surface of Mars, ready to begin seeking the signs of past life.' },
      { t: 22, speaker: 'Control room', text: 'Applause and cheering in mission control at JPL.' }
    ] },
  { id: 'a_jwst', modality: 'audio', title: 'Webb launch commentary', source: 'NASA TV broadcast', duration: 20,
    segments: [
      { t: 0, speaker: 'Commentator', text: 'Three, two, one, zero. Liftoff of the Ariane 5 rocket.' },
      { t: 6, speaker: 'Rob Navias', text: 'Liftoff from a tropical rainforest to the edge of time itself. James Webb begins a voyage back to the birth of the universe.' }
    ] },
  { id: 'a_cassini', modality: 'audio', title: 'Cassini Grand Finale — loss of signal', source: 'NASA/JPL broadcast', duration: 24,
    segments: [
      { t: 0, speaker: 'Earl Maize', text: 'The signal from the spacecraft is gone, and within the next 45 seconds, so will be the spacecraft.' },
      { t: 11, speaker: 'Earl Maize', text: 'Congratulations to you all. This has been an incredible mission, an incredible spacecraft, and you are all an incredible team. I am going to call this the end of mission.' }
    ] },
  { id: 'a_ingenuity', modality: 'audio', title: 'Ingenuity first flight confirmation', source: 'NASA/JPL broadcast', duration: 18,
    segments: [
      { t: 0, speaker: 'Håvard Grip', text: 'Altimeter data confirms that Ingenuity has performed its first flight, the first flight of a powered aircraft on another planet.' },
      { t: 10, speaker: 'MiMi Aung', text: 'We can now say that human beings have flown a rotorcraft on another planet.' }
    ] }
];

// Benchmark: queries with graded relevance judgements (2 = highly relevant, 1 = relevant).
const BENCH = [
  { id: 'q1', q: 'What did Buzz Aldrin look like standing on the lunar surface?', intent: 'image', rel: { i_aldrin: 2, t_apollo11: 1, a_apollo: 1 } },
  { id: 'q2', q: 'When and where did the Curiosity rover land?', intent: 'text', rel: { t_curiosity: 2, b_mars: 2, i_mars: 1 } },
  { id: 'q3', q: 'Show me the giant storm on Jupiter', intent: 'image', rel: { i_jupiter: 2, t_grs: 2, t_juno: 1 } },
  { id: 'q4', q: 'How large is the Webb primary mirror compared with Hubble?', intent: 'table', rel: { b_telescopes: 2, t_jwst: 2, t_hubble: 1, i_jwst: 1 } },
  { id: 'q5', q: 'Which planet has the most known moons?', intent: 'table', rel: { b_planets: 2 } },
  { id: 'q6', q: 'What did the astronauts say when the Eagle landed?', intent: 'audio', rel: { a_apollo: 2, t_apollo11: 1 } },
  { id: 'q7', q: 'heart-shaped region on Pluto', intent: 'image', rel: { i_pluto: 2, t_newhorizons: 2 } },
  { id: 'q8', q: 'How did the Cassini mission end?', intent: 'text', rel: { t_cassini: 2, a_cassini: 2, i_saturn: 1, b_outer: 1 } },
  { id: 'q9', q: 'first powered flight of an aircraft on another planet', intent: 'audio', rel: { a_ingenuity: 2, t_perseverance: 2 } },
  { id: 'q10', q: 'photo of the whole Earth seen from space', intent: 'image', rel: { i_earth: 2, t_bluemarble: 2, i_iss: 1 } },
  { id: 'q11', q: 'How are solar flares classified by strength?', intent: 'text', rel: { t_solar: 2, i_sun: 1 } },
  { id: 'q12', q: 'At what altitude does the space station orbit?', intent: 'text', rel: { t_iss: 2, i_iss: 1 } },
  { id: 'q13', q: 'columns of gas and dust where stars are born', intent: 'image', rel: { i_pillars: 2, t_hubble: 1 } },
  { id: 'q14', q: 'Which Mars rovers are still active today?', intent: 'table', rel: { b_mars: 2, t_curiosity: 1, t_perseverance: 1 } },
  { id: 'q15', q: 'commentary at the launch of the Webb telescope', intent: 'audio', rel: { a_jwst: 2, t_jwst: 1 } },
  { id: 'q16', q: 'How old are Saturn\'s rings?', intent: 'text', rel: { t_rings: 2, i_saturn: 1 } },
  { id: 'q17', q: 'gold hexagonal mirror segments', intent: 'image', rel: { i_jwst: 2, t_jwst: 2, b_telescopes: 1 } },
  { id: 'q18', q: 'Which mission flew past Pluto and when did it launch?', intent: 'table', rel: { b_outer: 2, t_newhorizons: 2, i_pluto: 1 } }
];

if (typeof window !== 'undefined') { window.CORPUS = CORPUS; window.BENCH = BENCH }
if (typeof globalThis !== 'undefined') { globalThis.CORPUS = CORPUS; globalThis.BENCH = BENCH }
if (typeof module !== 'undefined' && module.exports) { module.exports = { CORPUS, BENCH } }

