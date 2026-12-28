/* CodeMind offline knowledge pool.
   Curated question/answer pairs authored for this project.
   No remote calls, model downloads, or runtime API keys. */
(() => {
  "use strict";
  const entries = [
    ["what is the capital of france", "Paris is the capital of France."],
    ["what is the capital of australia", "Canberra is the capital of Australia."],
    ["what is the capital of japan", "Tokyo is the capital of Japan."],
    ["what is the capital of italy", "Rome is the capital of Italy."],
    ["what is the capital of germany", "Berlin is the capital of Germany."],
    ["what is the capital of spain", "Madrid is the capital of Spain."],
    ["what is the capital of canada", "Ottawa is the capital of Canada."],
    ["what is the capital of new zealand", "Wellington is the capital of New Zealand."],
    ["what is the capital of the united kingdom", "London is the capital of the United Kingdom."],
    ["what is the capital of the united states", "Washington, D.C. is the capital of the United States."],
    ["what is the largest planet", "Jupiter is the largest planet in our Solar System."],
    ["what is the smallest planet", "Mercury is the smallest planet in our Solar System."],
    ["how many planets are in the solar system", "There are eight recognised planets in our Solar System."],
    ["what planet is closest to the sun", "Mercury is the closest planet to the Sun."],
    ["what planet do we live on", "We live on Earth, the third planet from the Sun."],
    ["what is the sun", "The Sun is a star at the centre of our Solar System."],
    ["what causes day and night", "Day and night happen because Earth rotates. The side facing the Sun has day; the other side has night."],
    ["how long does earth take to orbit the sun", "Earth takes about 365.25 days to orbit the Sun, which is why leap years are used."],
    ["what is gravity", "Gravity is the attraction between objects with mass. Earth's gravity pulls objects towards the planet's centre."],
    ["what is photosynthesis", "Photosynthesis is how plants use light energy to turn water and carbon dioxide into sugars, releasing oxygen."],
    ["what do plants need to grow", "Most plants need light, water, air (including carbon dioxide), nutrients, and suitable temperatures."],
    ["what is an atom", "An atom is a basic unit of matter. It has a nucleus containing protons and usually neutrons, with electrons around it."],
    ["what are the three states of matter", "The three common states of matter are solid, liquid, and gas. Plasma is another state."],
    ["what is the boiling point of water", "Pure water boils at 100°C at standard atmospheric pressure. The boiling point changes with pressure."],
    ["what is the freezing point of water", "Pure water freezes at 0°C at standard atmospheric pressure."],
    ["what is the speed of light", "In a vacuum, light travels at exactly 299,792,458 metres per second, about 300,000 km/s."],
    ["how many continents are there", "A commonly taught model has seven continents: Africa, Antarctica, Asia, Europe, North America, Australia, and South America."],
    ["how many days in a leap year", "A leap year has 366 days. February has 29 days."],
    ["how many minutes in an hour", "There are 60 minutes in an hour."],
    ["how many seconds in a minute", "There are 60 seconds in a minute."],
    ["who wrote romeo and juliet", "William Shakespeare wrote Romeo and Juliet."],
    ["who was the first person on the moon", "Neil Armstrong was the first person to walk on the Moon, during Apollo 11 in 1969."],
    ["what is the tallest mountain", "Mount Everest is Earth's highest mountain above sea level."],
    ["what is the biggest ocean", "The Pacific Ocean is the largest and deepest of Earth's ocean basins."],
    ["what is a mammal", "A mammal is a vertebrate animal whose females produce milk for their young. Mammals are generally warm-blooded and have hair or fur at some stage."],
    ["what is a habitat", "A habitat is the natural place or environment where an organism lives and gets what it needs."],
    ["what is an ecosystem", "An ecosystem is a community of living organisms interacting with each other and with their non-living environment."],
    ["what is evaporation", "Evaporation is when a liquid changes into a gas at its surface."],
    ["what is condensation", "Condensation is when a gas cools and changes into a liquid."],
    ["what is electricity", "Electricity involves electric charge. Moving charge is called electric current."],
    ["what is renewable energy", "Renewable energy comes from sources that naturally replenish, such as sunlight, wind, and flowing water."],
    ["what is artificial intelligence", "Artificial intelligence is a field of computing that builds systems able to perform tasks associated with human intelligence, such as recognising patterns, understanding language, and planning."],
    ["what is machine learning", "Machine learning is a way to build systems that learn patterns from examples rather than relying only on hand-written rules."],
    ["what is a neural network", "A neural network is a mathematical model made from connected units with adjustable weights. Training changes those weights to reduce errors on examples."],
    ["what is an llm", "A large language model is a neural network trained on large text datasets to predict and generate language. Its capabilities depend on its training and design."],
    ["what is an algorithm", "An algorithm is a finite sequence of clear steps for solving a problem or completing a task."],
    ["what is a variable in programming", "A variable is a named place to store a value so a program can use it later."],
    ["what is a function in programming", "A function is a reusable block of code. It can accept inputs, perform work, and return a result."],
    ["what is a loop in programming", "A loop repeats code. A for loop is useful for a known sequence; a while loop repeats while a condition remains true."],
    ["what is javascript", "JavaScript is a programming language used to add behaviour to websites and to build servers, apps, and tools."],
    ["what is html", "HTML describes the structure and content of a webpage, such as headings, paragraphs, images, links, and forms."],
    ["what is css", "CSS controls the presentation of webpages, including colours, typography, spacing, layouts, and responsive behaviour."],
    ["what is python", "Python is a general-purpose programming language known for readable syntax and use in automation, web development, data science, and AI."],
    ["what is an api", "An API is an interface that lets software systems communicate through defined requests and responses."],
    ["what is json", "JSON is a text format for structured data. It supports objects, arrays, strings, numbers, booleans, and null."],
    ["what is git", "Git is a version-control system that records changes to files and helps people work with branches and history."],
    ["what is github", "GitHub hosts Git repositories and provides collaboration features such as pull requests, issues, code review, and automated workflows."],
    ["what is the difference between frontend and backend", "The frontend is the part users interact with. The backend handles server-side logic, data, authentication, and services."],
    ["what is responsive web design", "Responsive web design makes a page adapt to different screen sizes using flexible layouts, relative sizing, and media queries."],
    ["how do i centre a div with css", "Use CSS Grid: ` .parent { display: grid; place-items: center; min-height: 100vh; } `."],
    ["what does cpu stand for", "CPU stands for Central Processing Unit. It executes instructions and coordinates many operations in a computer."],
    ["what does ram do", "RAM is fast, temporary working memory used by a computer while programs are running. Its contents are normally lost when power is off."],
    ["what is the internet", "The internet is a global network of connected computer networks that communicate using shared protocols."],
    ["what is a browser", "A web browser is an application that retrieves and displays websites, and runs web technologies such as HTML, CSS, and JavaScript."]

    ,["how do plants make food", "Photosynthesis is how plants use light energy to turn water and carbon dioxide into sugars, releasing oxygen."]
    ,["how do plants make oxygen", "Plants release oxygen as a by-product of photosynthesis."]
    ,["why is the sky blue", "The sky looks blue because air molecules scatter shorter blue wavelengths of sunlight more strongly than longer red wavelengths."]
    ,["what is a black hole", "A black hole is a region of space where gravity is so strong that nothing, not even light, can escape from inside its event horizon."]
    ,["what is an eclipse", "An eclipse happens when one celestial body moves into the shadow of another or blocks its light from our view."]
    ,["what is the milky way", "The Milky Way is the galaxy that contains our Solar System."]
    ,["what is an electric circuit", "An electric circuit is a closed path that allows electric current to flow from a source through components and back."]
    ,["what is sound", "Sound is a vibration that travels through a medium, such as air, water, or solids, as a wave."]
    ,["what is a molecule", "A molecule is a group of two or more atoms held together by chemical bonds."]
    ,["what is the periodic table", "The periodic table organises chemical elements by their atomic number and repeating chemical properties."]
    ,["what is an ecosystem food chain", "A food chain shows how energy passes between organisms when one organism eats another."]
    ,["what is climate change", "Climate change is a long-term shift in temperatures and weather patterns. Recent global warming is mainly driven by human greenhouse-gas emissions."]
    ,["what is a volcano", "A volcano is an opening in Earth's crust where molten rock, gases, and ash can escape."]
    ,["what is an earthquake", "An earthquake is shaking of the ground caused by a sudden release of energy in Earth's crust, often along faults."]
    ,["what is the water cycle", "The water cycle describes how water moves through evaporation, condensation, precipitation, and collection."]
    ,["what is democracy", "Democracy is a system of government in which people have a role in choosing leaders or making decisions, often through voting."]
    ,["when did world war two end", "World War II ended in 1945. Fighting in Europe ended in May, and Japan formally surrendered in September."]
    ,["when did the first world war start", "World War I began in 1914 and ended in 1918."]
    ,["who was albert einstein", "Albert Einstein was a theoretical physicist best known for developing the theory of relativity."]
    ,["who was marie curie", "Marie Curie was a physicist and chemist whose research on radioactivity led to major scientific discoveries. She won Nobel Prizes in two different sciences."]
    ,["what is pi", "Pi (π) is the ratio of a circle's circumference to its diameter. It is approximately 3.14159."]
    ,["what is a prime number", "A prime number is a whole number greater than 1 that has exactly two positive divisors: 1 and itself."]
    ,["what is the area of a rectangle", "The area of a rectangle is its length multiplied by its width: A = length × width."]
    ,["what is the perimeter of a rectangle", "The perimeter of a rectangle is twice the sum of its length and width: P = 2(length + width)."]
    ,["what is a fraction", "A fraction represents part of a whole. The numerator is the top number and the denominator is the bottom number."]
    ,["what is a percentage", "A percentage is a way of expressing a number as a fraction of 100."]
    ,["what is the difference between weather and climate", "Weather describes short-term atmospheric conditions. Climate describes typical patterns over a much longer period."]
    ,["what is cybersecurity", "Cybersecurity is the practice of protecting devices, accounts, networks, and data from digital attacks and unauthorised access."]
    ,["what is encryption", "Encryption transforms readable information into coded data so that only someone with the appropriate key can read it."]
    ,["what is a database", "A database is an organised collection of data that can be stored, searched, updated, and managed."]
    ,["what is an operating system", "An operating system manages a computer's hardware and software resources and provides services for applications."]
    ,["what is cloud computing", "Cloud computing provides computing resources such as storage, servers, and databases over a network, usually the internet."]
    ,["what is a compiler", "A compiler translates source code into another form, often machine code or bytecode, so it can be executed."]
    ,["what is an open source project", "An open-source project makes its source code available under a licence that grants specified rights to use, inspect, modify, and share it."]
    ,["what is the difference between http and https", "HTTPS is HTTP protected by encryption using TLS. It helps protect data in transit and authenticate the website."]
    ,["what is a javascript promise", "A JavaScript Promise represents the eventual success or failure of an asynchronous operation. Use then/catch or async/await to handle it."]
    ,["what is dom in javascript", "The DOM (Document Object Model) is the browser's structured representation of a webpage, which JavaScript can inspect and change."]
    ,["how do i centre an element in css", "Use CSS Grid: .parent { display: grid; place-items: center; }. Give the parent a height if vertical centring is needed."]
    ,["how do i make text bold in css", "Use the CSS declaration font-weight: bold; or a numeric weight such as font-weight: 700;."]
    ,["how do i change a background colour in css", "Use the background-color property, for example: .panel { background-color: #202638; }."]
    ,["what is flexbox in css", "Flexbox is a CSS layout system for arranging items in a row or column and distributing space between them."]
    ,["what is css grid", "CSS Grid is a two-dimensional layout system for arranging content in rows and columns."]
    ,["what is an event listener in javascript", "An event listener runs a function when an event occurs, such as a click: button.addEventListener('click', handler)."]
  ];
  window.CodeMindKnowledgeBase = Object.freeze(entries.map(([question, answer]) => Object.freeze({ question, answer })));
})();