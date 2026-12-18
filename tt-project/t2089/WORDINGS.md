# Task 2089: the wordings, verbatim (blx04 job 502, HyperFlow-Flash, 6 forwards, dense, 10 s 1344x768)

Only the clause before the quoted line changes. The voice's label in the prompt our tree builds is
`<Audio 1>` (packing_ref2va.py:643, tree 2e7c94ca15d4; the authors' example names the same label:
hyperflow_h3/examples/generate_ref2va.py lines 5-6).

- K (control, task 1785's cartoon one-speaker prompt): `... The rabbit stands up, spreads its arms and
  says clearly, in a calm voice: "The quick delivery arrives on Tuesday morning before the market opens." ...`
- W1: `... says clearly, in a calm voice, speaking with the voice of <Audio 1>: "The quick delivery ..."`
- W2: `... says clearly, in an adult man's calm low voice: "The quick delivery ..."`
- W3: `... says clearly, in an adult man's calm low voice, speaking with the voice of <Audio 1>: "The quick delivery ..."`
- J (control, job 432's two-speaker prompt): `... The hedgehog gestures warmly ... and says cheerfully:
  "Welcome to Greenfield! We have the best new garden tools!". The rabbit then ...`
- JW: `... and says cheerfully, in an adult man's calm low voice, speaking with the voice of <Audio 1>:
  "Welcome to Greenfield! We have the best new garden tools!". The rabbit then ...` (the rabbit's line unchanged)

Prompt files: /home/smarton/fasth3/data/t2089/in/prompt-{W1,W2,W3,JW}.txt.
