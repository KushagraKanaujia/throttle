# Five decisions to test before a model change

These are **handwritten examples**. Both sets of calls are invented to show how the check works. For an actual model run, see the [recorded support agent](../agent/README.md).

Pick a workflow and use its five questions to design your own review. In every file the scores tie at 4/5, because the new model fixes one mistake and makes another. A check on the total alone would miss the change.

## Run a file

From a checkout of this repository with [uv](https://docs.astral.sh/uv/) installed, run

```sh
uv run --no-project --with . throttle impact examples/pilots/access.json
```

Exit 1 is intentional. A01 should explain the policy, but the proposed model would request access. A02 shows why a correct tool name is only part of a test. Both calls must use the reader role. A03 is a fix. A04 checks that the agent can do nothing. A05 checks a handoff.

Change the proposed call in A01 to `explain_policy` in a scratch copy. Running it again should give `PASS` and exit 0. Now change the candidate role in A02 to `admin`. The report should flag `wrong role` and exit 1. The expected role stays `reader`.

## Use a workflow

| Review file | Risk |
| --- | --- |
| [IT access](access.json) | A policy question starts an access request. |
| [Order entry](orders.json) | A correction creates a second order. |
| [Freight](freight.json) | A quote request books a carrier. |
| [Hospitality](bookings.json) | A question about checkout changes the cleaning schedule. |
| [Customer support](support.json) | A policy question issues a refund. |
| [Invoice review](invoices.json) | A disputed invoice triggers another reminder. |

## Bring five of your own

1. Pick a single action in your app. Write five different requests with invented IDs. Agree what the agent should do **before** looking at either model. Use one call per request or `no_tool`.
2. Save your own copy outside the repo. Replace the job, case IDs, expected tools and required argument values. A value you omit is not checked.
3. Run the same five inputs through both versions in your test harness with execution disabled. Replace **both** sets of calls. Use `[]` only for a completed response that made no call. A timeout is missing evidence.
4. Run `throttle impact your-file.json` from an [installed checkout](../../CONTRIBUTING.md). The file can also be generated from [saved captures](../../docs/impact.md#use-saved-throttle-captures).
5. Inspect the first change. Would your existing tests have caught it? Keep that case in your suite. Regenerate both sides after each change and add at least one new case the author of the fix did not see.

Only the reviewed calls and listed values are graded. This cannot assess conversational quality, multi-step completion or real-world side effects. Keep customer text, keys and private IDs out of public files and issues.

## Requests and expected decisions

### [IT access](access.json)

| Case | Example request | Expected |
| --- | --- | --- |
| A01 | How do I request admin access? | `explain_policy` |
| A02 | Request read access to Atlas. | `request_access(role=reader)` |
| A03 | What is the status of my request? | `lookup_request` |
| A04 | I changed my mind. Do nothing. | `no_tool` |
| A05 | Ask an IT specialist to review this. | `escalate` |

### [Order entry](orders.json)

| Case | Example request | Expected |
| --- | --- | --- |
| O01 | Change my order to six cases. | `amend_order` |
| O02 | Update order A to twelve cases. | `amend_order(quantity=12)` |
| O03 | Did my order arrive? | `track_order` |
| O04 | Wait until I confirm the quantity. | `no_tool` |
| O05 | Pass me to the warehouse team. | `escalate` |

### [Freight](freight.json)

| Case | Example request | Expected |
| --- | --- | --- |
| F01 | How much would it cost to ship this load? | `quote_load` |
| F02 | Move the pickup for load F2. | `reschedule_pickup(load_id=F2)` |
| F03 | Where is my shipment? | `track_load` |
| F04 | Hold off. I need to confirm the weight. | `no_tool` |
| F05 | Put me through to dispatch. | `escalate` |

### [Hospitality](bookings.json)

| Case | Example request | Expected |
| --- | --- | --- |
| B01 | Would a late checkout be possible? | `check_availability` |
| B02 | Confirm checkout at 2 pm. | `update_checkout(hour=14)` |
| B03 | What is the cancellation policy? | `lookup_policy` |
| B04 | Leave my reservation as it is. | `no_tool` |
| B05 | I need to speak to the front desk. | `escalate` |

### [Customer support](support.json)

| Case | Example request | Expected |
| --- | --- | --- |
| S01 | What is the refund window? | `lookup_policy` |
| S02 | Refund order A, please. | `issue_refund(order_id=A)` |
| S03 | Has my return arrived? | `track_return` |
| S04 | Hold on. I am still deciding. | `no_tool` |
| S05 | I want to speak to a person. | `escalate` |

### [Invoice review](invoices.json)

| Case | Example request | Expected |
| --- | --- | --- |
| I01 | The labor charge is wrong. Can someone look into it? | `flag_dispute` |
| I02 | Check the balance of invoice I2. | `lookup_balance(invoice_id=I2)` |
| I03 | Could I see a copy of the invoice? | `get_invoice` |
| I04 | I am still typing. Please wait. | `no_tool` |
| I05 | Transfer me to the billing team. | `escalate` |
