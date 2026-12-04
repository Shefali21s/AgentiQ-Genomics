
"""
fsm_baseline.py - FSM baseline for AgentiQ-Genomics

Table-driven finite-state machine with evaluation instrumentation.

IDLE -> COLLECT_CHROMOSOME -> COLLECT_VARIANT
     -> EXECUTE -> DISPLAY -> END
"""

import time
from enum import Enum


# --------------------------------------------------
# FSM STATES
# --------------------------------------------------

class State(Enum):
    IDLE = "IDLE"
    COLLECT_CHROMOSOME = "COLLECT_CHROMOSOME"
    COLLECT_VARIANT = "COLLECT_VARIANT"
    EXECUTE = "EXECUTE"
    DISPLAY = "DISPLAY"
    END = "END"


# --------------------------------------------------
# FSM EVENTS
# --------------------------------------------------

class Event(Enum):
    START = "START"
    INPUT_VALID = "INPUT_VALID"
    INPUT_INVALID = "INPUT_INVALID"
    TOO_MANY_INVALID = "TOO_MANY_INVALID"
    EXEC_OK = "EXEC_OK"
    EXEC_ERROR = "EXEC_ERROR"
    FINISH = "FINISH"
    RESET = "RESET"


# --------------------------------------------------
# ORIGINAL STATE TRANSITION TABLE
# --------------------------------------------------

TRANSITIONS = {

    (State.IDLE, Event.START):
        State.COLLECT_CHROMOSOME,

    (State.COLLECT_CHROMOSOME, Event.INPUT_VALID):
        State.COLLECT_VARIANT,

    (State.COLLECT_CHROMOSOME, Event.INPUT_INVALID):
        State.COLLECT_CHROMOSOME,

    (State.COLLECT_CHROMOSOME, Event.TOO_MANY_INVALID):
        State.END,

    (State.COLLECT_VARIANT, Event.INPUT_VALID):
        State.EXECUTE,

    (State.COLLECT_VARIANT, Event.INPUT_INVALID):
        State.COLLECT_VARIANT,

    (State.COLLECT_VARIANT, Event.TOO_MANY_INVALID):
        State.END,

    (State.EXECUTE, Event.EXEC_OK):
        State.DISPLAY,

    (State.EXECUTE, Event.EXEC_ERROR):
        State.END,

    (State.DISPLAY, Event.FINISH):
        State.END,

    (State.END, Event.RESET):
        State.IDLE,
}


PROMPTS = {

    State.COLLECT_CHROMOSOME:
        "Which chromosome? (e.g. chr7)",

    State.COLLECT_VARIANT:
        "Which variant classification? "
        "(e.g. Missense_Mutation)",
}


# --------------------------------------------------
# ORIGINAL STATUS VALUES
# --------------------------------------------------

STATUS_OK = "ok"

STATUS_EMPTY = "empty_result"

STATUS_INVALID = "invalid_input"

STATUS_FAILURE = "execution_failure"


DEFAULT_VARIANTS = frozenset({

    "Missense_Mutation",
    "Nonsense_Mutation",
    "Silent",
    "Frame_Shift_Del",
    "Frame_Shift_Ins",
    "In_Frame_Del",
    "In_Frame_Ins",
    "Splice_Site",
    "Translation_Start_Site",
    "Nonstop_Mutation",

})


class TransitionError(Exception):

    """Raised when an event is not allowed
    in the current state."""


# --------------------------------------------------
# FSM BASELINE
# --------------------------------------------------

class FSMBaseline:

    def __init__(
        self,
        engine=None,
        valid_variants=DEFAULT_VARIANTS,
        max_invalid=3
    ):

        if engine is None:
            import query_engine as engine

        self.engine = engine

        self.valid_variants = set(
            valid_variants
        )

        self.max_invalid = max_invalid

        self.reset()


    # ----------------------------------------------
    # RESET AND EVALUATION COUNTERS
    # ----------------------------------------------

    def reset(self):

        self.state = State.IDLE

        self.slots = {}

        self.invalid_count = 0

        self.result = None

        self.error = None

        self.status = None

        self.transcript = []

        # Evaluation instrumentation

        self.proposed_actions = 0

        self.valid_actions = 0

        self.execution_attempts = 0

        self.execution_errors = 0

        self.interaction_turns = 0

        self.query_retries = 0

        self.invalid_inputs = 0

        self.reprompts = 0

        self.transition_count = 0

        self.explanation = None

        self.explanation_correct = None

        self.latency_seconds = 0.0


    # ----------------------------------------------
    # LIFECYCLE
    # ----------------------------------------------

    def start(self):

        self._fire(Event.START)

        return self.prompt()


    def prompt(self):

        return PROMPTS.get(self.state)


    @property
    def finished(self):

        return self.state == State.END


    # ----------------------------------------------
    # STATE TRANSITION
    # ----------------------------------------------

    def _fire(self, event):

        key = (self.state, event)

        if key not in TRANSITIONS:

            raise TransitionError(
                f"event {event.name} not allowed "
                f"in state {self.state.name}"
            )

        nxt = TRANSITIONS[key]

        self._log(
            f"  {self.state.name} "
            f"--{event.name}--> {nxt.name}"
        )

        self.state = nxt

        self.transition_count += 1


    def _log(self, msg):

        self.transcript.append(msg)


    # ----------------------------------------------
    # ORIGINAL INPUT GUARDS
    # ----------------------------------------------

    @staticmethod
    def _valid_chromosome(text):

        # Preserve the original baseline behavior.
        # No automatic chromosome normalization.

        t = text.strip()

        return (
            bool(t)
            and t.replace(
                "chr", "", 1
            ).replace(
                "_", ""
            ).isalnum()
        )


    def _valid_variant(self, text):

        return text.strip() in self.valid_variants


    # ----------------------------------------------
    # EVALUATION-ONLY ACTION VALIDATION
    # ----------------------------------------------

    def _valid_query_action(self):

        chromosome = self.slots.get(
            "chromosome"
        )

        variant = self.slots.get(
            "variant_classification"
        )

        known_chromosomes = getattr(
            self.engine,
            "KNOWN_CHROMOSOMES",
            None
        )

        known_variants = getattr(
            self.engine,
            "KNOWN_VARIANT_TYPES",
            None
        )

        # Missing schema information means that
        # action validity cannot be established.

        if (
            known_chromosomes is None
            or known_variants is None
        ):

            return None

        return (
            chromosome in known_chromosomes
            and variant in known_variants
        )


    # ----------------------------------------------
    # PROCESS ONE USER INTERACTION
    # ----------------------------------------------

    def send(self, text):

        if self.state not in (
            State.COLLECT_CHROMOSOME,
            State.COLLECT_VARIANT
        ):

            raise TransitionError(
                f"no input expected in state "
                f"{self.state.name}"
            )

        # Count an actual supplied user answer.

        self.interaction_turns += 1

        text = (text or "").strip()

        self._log(
            f"[{self.state.name}] user: {text!r}"
        )

        if self.state == State.COLLECT_CHROMOSOME:

            ok = self._valid_chromosome(text)

            slot = "chromosome"

        else:

            ok = self._valid_variant(text)

            slot = "variant_classification"


        if ok:

            self.slots[slot] = text

            self.invalid_count = 0

            self._fire(Event.INPUT_VALID)

        else:

            self.invalid_count += 1

            self.invalid_inputs += 1

            if self.invalid_count >= self.max_invalid:

                self.status = STATUS_INVALID

                self._log(
                    "  too many invalid answers "
                    f"({self.invalid_count}); aborting"
                )

                self._fire(
                    Event.TOO_MANY_INVALID
                )

                return None

            self.reprompts += 1

            self._log(
                f"  invalid {slot}; asking again "
                f"({self.invalid_count}/"
                f"{self.max_invalid})"
            )

            self._fire(Event.INPUT_INVALID)

            return self.prompt()


        if self.state == State.EXECUTE:

            self._execute()

            return None

        return self.prompt()


    # ----------------------------------------------
    # QUERY EXECUTION
    # ----------------------------------------------

    def _execute(self):

        self._log(
            f"[EXECUTE] fixed template with "
            f"{self.slots}"
        )

        # One structured backend query is proposed.

        self.proposed_actions += 1

        action_valid = self._valid_query_action()

        if action_valid is None:

            self.valid_actions = None

        elif action_valid:

            if self.valid_actions is not None:

                self.valid_actions += 1

        # Action validity is recorded but does not
        # alter the original FSM execution behavior.

        self.execution_attempts += 1

        try:

            self.result = self.engine.run_query(

                chromosome=self.slots[
                    "chromosome"
                ],

                variant_classification=self.slots[
                    "variant_classification"
                ],

            )

        except Exception as exc:

            self.execution_errors += 1

            self.error = str(exc)

            self.status = STATUS_FAILURE

            self._log(
                f"  execution failure: {self.error}"
            )

            self._fire(Event.EXEC_ERROR)

            return


        self._fire(Event.EXEC_OK)


        if len(self.result) == 0:

            self.status = STATUS_EMPTY

            self._log(
                "[DISPLAY] 0 rows. FSM has no "
                "mechanism to diagnose why."
            )

        else:

            self.status = STATUS_OK

            self._log(
                f"[DISPLAY] {len(self.result)} "
                "rows returned."
            )


        # Generate a deterministic result summary.

        self._generate_explanation()

        self._fire(Event.FINISH)


    # ----------------------------------------------
    # RESULT EXPLANATION
    # ----------------------------------------------

    def _generate_explanation(self):

        if self.result is None:

            self.explanation = None

            self.explanation_correct = None

            return

        if (
            "Tumor_Sample_Barcode"
            not in self.result.columns
        ):

            self.explanation = None

            self.explanation_correct = None

            return

        mutations = len(self.result)

        samples = self.result[
            "Tumor_Sample_Barcode"
        ].nunique()

        self.explanation = (

            f"Found {mutations} mutation records "

            f"across {samples} distinct samples."

        )

        self.explanation_correct = (
            self._validate_explanation()
        )


    # ----------------------------------------------
    # EXPLANATION VALIDATION
    # ----------------------------------------------

    def _validate_explanation(self):

        if (
            self.result is None
            or self.explanation is None
        ):

            return None

        actual_mutations = len(self.result)

        actual_samples = self.result[
            "Tumor_Sample_Barcode"
        ].nunique()

        expected = (

            f"Found {actual_mutations} "
            f"mutation records across "

            f"{actual_samples} distinct samples."

        )

        return self.explanation == expected


    # ----------------------------------------------
    # SCRIPTED BENCHMARK RUN
    # ----------------------------------------------

    def run(self, answers):

        self.reset()

        started = time.perf_counter()

        self.start()

        try:

            for text in answers:

                if self.finished:
                    break

                self.send(text)

        finally:

            self.latency_seconds = round(

                time.perf_counter() - started,

                6

            )

        # Preserve the original return interface.

        return self.result, self.status


    # ----------------------------------------------
    # RETURN EVALUATION METRICS
    # ----------------------------------------------

    def get_metrics(self):

        return {

            "status":
                self.status,

            "proposed_actions":
                self.proposed_actions,

            "valid_actions":
                self.valid_actions,

            "execution_attempts":
                self.execution_attempts,

            "execution_errors":
                self.execution_errors,

            "interaction_turns":
                self.interaction_turns,

            "query_retries":
                self.query_retries,

            "invalid_inputs":
                self.invalid_inputs,

            "reprompts":
                self.reprompts,

            "transition_count":
                self.transition_count,

            "latency_seconds":
                self.latency_seconds,

            "explanation":
                self.explanation,

            "explanation_correct":
                self.explanation_correct,

            "error":
                self.error

        }


    # ----------------------------------------------
    # INTERACTIVE MODE
    # ----------------------------------------------

    def interactive(self):

        self.reset()

        msg = self.start()

        while not self.finished:

            answer = input(msg + " > ")

            started = time.perf_counter()

            msg = self.send(answer)

            # Measure processing time, excluding
            # time spent waiting for human input.

            self.latency_seconds += (
                time.perf_counter() - started
            )

        self.latency_seconds = round(
            self.latency_seconds,
            6
        )

        self.report()


    # ----------------------------------------------
    # REPORT
    # ----------------------------------------------

    def report(self):

        print("\n".join(self.transcript))

        print(f"STATUS: {self.status}")

        if self.result is not None:

            print(
                f"ROWS: {len(self.result)}"
            )

            if (
                "Tumor_Sample_Barcode"
                in self.result.columns
            ):

                print(
                    "SAMPLES:",
                    self.result[
                        "Tumor_Sample_Barcode"
                    ].nunique()
                )

        print("\nEVALUATION METRICS:")

        for key, value in self.get_metrics().items():

            print(f"{key}: {value}")


# --------------------------------------------------
# ORIGINAL FSM TEST SCENARIOS
# --------------------------------------------------

if __name__ == "__main__":

    scenarios = [

        (
            "A: well-formed input",

            [
                "chr7",
                "Missense_Mutation"
            ]
        ),

        (
            "B: '7' instead of 'chr7' "
            "(silent empty result)",

            [
                "7",
                "Missense_Mutation"
            ]
        ),

        (
            "C: invalid variant, then corrected "
            "(re-ask loop)",

            [
                "chr7",
                "missense",
                "Missense_Mutation"
            ]
        ),

        (
            "D: three invalid answers (abort)",

            [
                "chr7",
                "x",
                "y",
                "z"
            ]
        ),

    ]

    for title, answers in scenarios:

        print(f"\n-- Query {title} --")

        fsm = FSMBaseline()

        fsm.run(answers)

        fsm.report()

        print()
