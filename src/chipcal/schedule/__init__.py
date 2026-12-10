"""The schedule protocol: a second, code-based interface beside the JSON node interface.

The agent writes qblox-scheduler code in a sandbox. The real Qblox compiler turns it into a schedule,
the client there reduces the compiled schedule to an *event list* (plain JSON), and this package, on the
trusted side, validates that event list, prices it, simulates it on the same cell model as the nodes and
returns acquisition bins. The event list is the action: it is what is executed, priced, logged and replayed.

Nothing in this package imports qblox-scheduler, QCoDeS or anything the sandbox produced. The only thing that
crosses the boundary is JSON that ``events.parse`` accepted.

    events      the event-list schema, its strict validator and canonical form
    plan        what an event list asks for, the requests that are refused, and its lab-time price
    executor    runs a plan on ``Cell`` (or the first-light model) and draws the acquisition bins
    node_events the event list of every existing node, as a test oracle and for a reference policy
    session     the trusted side of one episode: chip, lab clock, budget, commits, score, log
    sandbox     the operating-system boundary the agent's interpreter runs behind
    prompt      what the model is told: the instruments, the pinned API, the limits; at guidance "full" also
                where the sandbox's reference material is, two worked examples and common mistakes
    episode     one episode of the code interface: a reply in, its code run in the sandbox, an observation out
    runner      a whole episode against a model, written to a folder that can be resumed and replayed
    probes      degenerate code policies that must score at the floor
    client/     the files copied into the sandbox (never imported here), and the pins and the fetch script of
                the reference material, which is downloaded when a sandbox is set up and never stored here
"""
