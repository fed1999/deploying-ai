# Assignment 2 — Multi-Service Chat Client

## Overview

This project implements a multi-service AI chat assistant using **Gradio**.  
A single chat interface routes user requests to different backend services using an LLM-based intent router.

Instead of building separate applications, the system decides automatically which service should handle each message while maintaining short-term conversation memory.

The project demonstrates:
- External API usage
- Semantic retrieval (RAG)
- Function calling
- Guardrails and safe routing

---

## Services

### Service 1 — Weather Assistant

Provides real-time weather information using the **Open-Meteo API**.

Workflow:
1. User asks about weather.
2. The app geocodes the location.
3. Current weather data is retrieved from Open-Meteo.
4. An LLM rewrites the structured API output into a natural response.

The system remembers the last location, allowing follow-up questions such as:
- *“Do I need a jacket?”*
- *“What about tomorrow?”*

---

### Service 2 — Semantic Knowledge Base (ChromaDB)

Implements semantic search over a locally stored knowledge base.

A synthetic Ontario micro-adventure dataset was generated and embedded using:

- embedding model: `all-MiniLM-L6-v2`
- vector database: **ChromaDB (persistent mode)**

User questions are embedded and matched against stored documents.  
Retrieved snippets are then provided to the LLM to generate grounded answers.

As required by the assignment:
- the embedding/build scripts are included
- the persisted database is used directly at runtime

---

### Service 3 — Micro-Adventure Planner (Function Calling)

This service demonstrates **LLM function calling**.

When a planning request is detected, the model calls a local function:

make_micro_adventure_plan()

The LLM extracts structured constraints such as:
- city
- duration
- budget
- group size
- transportation
- vibe/preferences

The function deterministically generates:
- itinerary
- packing list
- budget breakdown
- safety notes

Planner responses may also be grounded using relevant snippets retrieved from Service 2.

---

### Service 4 — Joke Generator (Function Calling)

A lightweight service demonstrating function calling with a local tool.

The LLM calls:

get_random_joke()

which returns a joke from a predefined safe dataset.  
The model then presents the joke conversationally.

This satisfies the Service 3 requirement because function calling can invoke **local functions**, not only third-party APIs.

---

## Chat Interface

The interface is implemented using **Gradio** and includes:

- multi-service routing
- conversation memory
- selectable response tone:
  - Neutral
  - Victorian English
  - Bugs Bunny style
- immediate display of user messages before responses

All services are accessed through a single conversational UI.

---

## Guardrails

The application includes basic safety protections:

- restricted topics are blocked according to assignment rules
- prompt injection attempts are detected
- system prompts and hidden instructions cannot be exposed

---

## Design Decisions

- An LLM router was used instead of keyword rules for flexible intent detection.
- ChromaDB was selected for simple local semantic retrieval.
- Planner logic is deterministic to make tool usage transparent and easy to evaluate.
- Function calling is demonstrated using locally implemented tools.
- Services are modular but exposed through one unified chat experience.

## Example Queries

- weather in Toronto
- Do I need a jacket?
- recommend a quiet winter micro-adventure near Toronto
- Plan a 3-hour outing under $40 for 2 people
- tell me a joke