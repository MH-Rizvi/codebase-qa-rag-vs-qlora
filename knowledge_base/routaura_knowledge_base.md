# Part 1 — Project Overview and System Architecture

## 1.1 Introduction

RoutAura is an agentic AI-powered trip-planning application designed primarily for professional drivers, particularly school bus operators. Its purpose is to simplify the process of creating, managing, retrieving, and modifying trips through natural-language interactions.

Traditional route-planning applications generally require users to interact with structured forms, manually enter destinations, or navigate several screens to modify an existing route. RoutAura introduces a conversational interface that allows drivers to express their intentions using ordinary language.

For example, a driver might want to create a route containing several destinations, retrieve a previously saved trip, or add another stop to an existing route. Instead of manually performing every operation, the user can communicate the desired action to the application's AI agent.

The backend interprets the request, determines which operations are necessary, invokes the appropriate tools, and returns a natural-language response.

RoutAura also contains functionality beyond ordinary trip planning. These capabilities include conversational questions about previous trips, professional-driving compliance assistance, voice transcription, location autocomplete, and route statistics.

The application therefore combines several different technologies:

- Large language models for natural-language understanding and generation.
- Agent orchestration for deciding which operations to execute.
- Backend tools for interacting with application functionality.
- Relational database storage for trips, stops, user profiles, and history.
- External mapping services for location-related operations.
- Vector retrieval for professional-driving compliance information.

An important architectural distinction is that not every capability uses the same retrieval mechanism. Saved-trip search, trip-history question answering, and CDL compliance retrieval have different implementations and must be understood separately.

## 1.2 Project Objectives and Target Users

RoutAura is designed around the needs of professional drivers who repeatedly travel between multiple destinations and need to manage routes efficiently.

Its primary target users are school bus operators. Medical transportation professionals represent another potential user group.

The application's objectives include:

1. Conversational trip creation: Allow users to describe routes naturally rather than manually entering every detail through a conventional form.
2. Trip retrieval: Allow users to find previously saved trips using descriptions or destination names.
3. Trip modification: Support operations such as adding, removing, or replacing destinations.
4. Trip history access: Allow users to ask questions about previously recorded trips.
5. Compliance assistance: Retrieve relevant information from professional-driving documentation.
6. Location resolution: Convert user-provided destination descriptions into geographic locations.
7. Voice interaction: Support audio transcription as an alternative input method.
8. Route information: Provide route-related statistics through external mapping services.

These objectives require more than a conventional chatbot. A standard language model can generate text, but it cannot independently perform authenticated database operations or modify a user's saved trips. RoutAura addresses this distinction through an agent architecture connected to backend tools.

## 1.3 High-Level System Architecture

RoutAura follows a frontend-backend architecture.

The frontend provides the user interface and communicates with the backend through HTTP requests. The backend is responsible for authentication, application logic, agent execution, database operations, and external service integrations.

The major architectural layers are described below.

### 1.3.1 Frontend Layer

The frontend is the user's primary point of interaction with RoutAura.

It provides the interface through which users can communicate with the AI assistant and access application functionality.

The frontend sends requests to backend endpoints and receives structured responses. Authentication information is also supplied when accessing protected functionality.

The frontend is not responsible for independently executing the AI agent's database operations. Those operations are handled by the backend.

### 1.3.2 Backend API Layer

The backend is implemented using FastAPI.

FastAPI exposes HTTP endpoints that allow the frontend and other application components to interact with RoutAura.

The RoutAura backend provides functionality for:

- Agent conversations.
- User authentication.
- Trip management.
- Trip history.
- Compliance queries.
- Voice transcription.
- Places autocomplete.
- Route statistics.
- Administrative metrics.

Different routers organize these responsibilities into separate modules.

For example, the agent router handles conversational requests, while the compliance router exposes document-ingestion and compliance-query functionality.

The backend also uses dependency injection for concerns such as database sessions and authenticated-user access.

### 1.3.3 Agent Orchestration Layer

The agent orchestration layer is one of RoutAura's most important components.

It is implemented using LangChain's agent functionality, including:

- `AgentExecutor`
- `create_react_agent`
- `PromptTemplate`
- `RoutAuraOutputParser`, a custom output parser.

The architecture follows the ReAct approach: reasoning and acting.

Rather than treating every request as a simple text-generation problem, the agent can determine that an operation requires an external tool.

For example, a request to retrieve a saved trip requires access to stored application data. The agent can select a trip-search tool, inspect the result, and use the returned information to formulate its response.

The agent configuration sets a maximum of 20 iterations and enables parsing-error handling. It also uses an LLMOps callback handler for execution monitoring.

This architecture allows the language model to coordinate application operations while keeping actual database and external-service interactions inside backend functions.

### 1.3.4 Database Layer

RoutAura uses SQLAlchemy ORM models to represent user profiles, saved trips, route stops, trip-launch history, language-model logs, and API usage records. These models define the application's main relational entities and their relationships. Detailed model fields and database structures are described in Part 3.

## 1.4 Retrieval Architecture Overview

An important characteristic of RoutAura is that its different information-retrieval features do not all use the same technology.

### 1.4.1 Trip and History Retrieval

Saved-trip searching inside the agent uses SQL pattern matching.

The history question-answering service also uses SQL-based retrieval.

The history service queries trip-history records and related trip information, then uses an LLM to generate a natural-language answer.

### 1.4.2 CDL Compliance Retrieval

The compliance service uses a separate retrieval architecture.

It relies on:

- FastEmbed for text embeddings.
- PostgreSQL pgvector for vector storage and similarity search.
- A configured similarity threshold.
- Source metadata associated with indexed document chunks.

The compliance service defines a similarity threshold of 0.70.

This system is intended to retrieve relevant passages from professional-driving documentation before generating an answer.

The distinction is fundamental:

- Trip history: SQL-based retrieval followed by language-model response generation.
- CDL compliance: Embedding-based retrieval using pgvector followed by grounded response generation.

# Part 2 — Agent Execution, Tools, Authentication, and LLM Infrastructure

## 2.1 The Agent's Role in RoutAura

RoutAura uses an agent-based architecture to interpret driver requests and perform route-planning operations. Rather than relying on a single language-model response, the system uses an LLM connected to a collection of backend tools.

The agent is implemented in `backend/app/agent/core.py` using LangChain's `AgentExecutor` and `create_react_agent`. Its purpose is to translate natural-language requests into sequences of operations, such as resolving locations, retrieving saved trips, modifying an existing route, and checking professional driving compliance information.

The system defines eight registered tools. The agent selects tools according to the driver's request and the instructions in its system prompt.

## 2.2 The ReAct Agent Architecture

RoutAura uses the ReAct (Reasoning and Acting) agent pattern. The architecture allows the model to select a tool, receive its result, and continue processing before producing a user-facing response.

The agent is initialized with:

- A language model obtained through the Groq/Gemini provider manager.
- Eight registered tools.
- A system prompt containing routing and compliance procedures.
- A custom output parser named `RoutAuraOutputParser`.
- A maximum of 20 agent iterations.
- Parsing-error handling.
- A callback handler for LLM operations.
- Intermediate-step collection.

The agent returns intermediate tool steps alongside its final response. RoutAura uses these steps to determine which operations were performed and to extract route information.

## 2.3 The Eight Registered Agent Tools

The following tools are registered in `backend/app/agent/core.py`.

### 2.3.1 geocode_stop

This tool converts a driver's textual description of a location into geographic information. It accepts a place name, street name, or address description and calls the geocoding service.

A successful result can include latitude, longitude, and a formatted address. If the location cannot be resolved, the tool returns an error so the agent can request a more specific description.

The tool uses the driver's configured city as geographic context, with Hicksville, New York, as its fallback.

### 2.3.2 search_saved_trips

This tool searches the authenticated driver's saved trips by name.

It uses PostgreSQL queries with ILIKE matching and returns up to three matching trips, including their IDs and stop counts. The query is restricted to the current user's trips.

The tool is intended to identify a saved trip before the agent retrieves its complete details.

### 2.3.3 search_trips_by_stop

This tool answers questions about which saved trips contain a particular location.

It searches stop labels and resolved addresses by joining the trips and stops tables. It also applies simple query normalization, including handling certain plural forms.

The results are grouped by trip and show the matching trip names and stop labels. The query is restricted to the authenticated user's data.

### 2.3.4 get_trip_by_id

This tool retrieves the complete details of a saved trip using its integer ID.

It calls the trip service and returns the trip's name, notes, and ordered stops. Stop information includes position, label, resolved address, coordinates, and notes.

The tool requires a valid user context and retrieves the trip using both the trip ID and user identity.

### 2.3.5 get_recent_history

This tool retrieves recent trip-launch history.

It accepts a number of days to look back, defaulting to seven days. It queries the trip-history records belonging to the current user and orders them by launch time.

The returned information includes trip IDs, trip names, and launch timestamps.

### 2.3.6 save_trip

This tool saves a newly created route to the database.

It accepts a JSON string containing a trip name and its stops. The input is validated using the project's trip-creation schema before being passed to the trip service.

An important implementation detail is that the tool attempts to replace coordinates supplied by the language model with the coordinates already stored in the active route context. This helps preserve the original geocoding results rather than relying on coordinates reconstructed by the model.

Saving requires an authenticated user context.

### 2.3.7 modify_route

This tool modifies an existing active route. Its supported actions are adding, removing, and replacing stops.

The tool receives structured JSON containing an action, a position, and, when necessary, a location query and optional business name. Positions supplied by the user-facing interface are one-based and are converted to Python's zero-based list indexing.

For adding or replacing a location, the tool uses the geocoding service. Removing a stop updates the remaining stop positions.

The tool operates on the active route maintained through request-scoped context.

### 2.3.8 check_compliance

This tool connects the agent to RoutAura's professional driving compliance functionality.

The system prompt requires the agent to use it for questions concerning CDL requirements, hours of service, inspections, air brakes, railroad crossings, school bus procedures, cargo securement, and other professional-driving safety or legal topics.

Its purpose is to retrieve relevant information from the compliance knowledge base rather than allowing the model to answer such questions solely from its pretrained knowledge.

## 2.4 How the System Prompt Controls Agent Behaviour

The agent's instructions are defined in `backend/app/agent/prompts.py`.

The prompt establishes RoutAura's identity as an AI assistant for bus and delivery drivers. It also defines how the agent should handle different categories of requests.

Important instructions include:

- Casual conversation: Greetings and short acknowledgements should receive brief responses without unnecessary tool calls.
- Route creation: Every stop in a new route must be geocoded individually and in order.
- Saved-trip retrieval: The agent must search for a trip and retrieve its complete details before claiming that it has loaded the trip.
- Route modification: Existing routes must be modified using the dedicated modification tool.
- Compliance questions: The compliance tool must be used before answering questions about professional driving rules and safety.
- Conversation continuity: The agent receives recent conversation history to help interpret short or ambiguous replies.
- User-facing responses: Internal tool traces and reasoning-format labels must not be exposed to drivers.

The prompt also instructs the agent not to manually reproduce route lists when the frontend already displays route information through its route-card interface.

## 2.5 Request Context and Route State

RoutAura uses Python context variables in `backend/app/agent/tools.py` to provide request-specific information to tools.

These include:

- `user_id_ctx`, which stores the current user's identity.
- `user_city_ctx`, which stores the user's geographic context.
- `active_route_ctx`, which stores the active route's stop information.

Before executing the agent, `core.py` sets these context variables for the current request. The active route is deep-copied so that modifications do not unintentionally alter the original route snapshot used for comparison.

This design allows tools to access the appropriate user and route context without requiring every tool call to receive all request information as an explicit argument.

## 2.6 Route Extraction After Agent Execution

The agent's final text response is not the only output RoutAura needs. The application also needs structured stop information to update the route interface.

After execution, `core.py` examines the agent's intermediate tool steps.

The implementation uses multiple extraction stages:

1. It extracts stops returned by geocoding operations.
2. If a saved trip was retrieved, its stored stops receive priority.
3. It checks the active route context for modifications.
4. If structured route information is still unavailable, it attempts to extract stops from numbered coordinate lines in the response text.

The implementation also detects certain consecutive geocoding retries so that a refined location query can replace an earlier result rather than being treated as an additional stop.

When the route changes and contains at least two stops, RoutAura calls its directions service to calculate route statistics. These statistics are returned as structured response fields for the frontend.

## 2.7 Authentication and Authorization

RoutAura uses Supabase authentication.

The authentication dependency is implemented in `backend/app/auth.py`. It obtains a bearer token through FastAPI's OAuth2 security dependency and validates it using:

`supabase.auth.get_user(token)`

If the token cannot be validated or the authenticated user cannot be retrieved, the dependency returns an HTTP 401 response.

The same file defines an `admin_required` dependency. It first authenticates the user and then checks the user's role in the `user_profiles` table. Users without the admin role receive an HTTP 403 response.

This separates authentication (establishing the user's identity) from authorization (checking whether that user has permission to perform a particular operation).

## 2.8 User Data Isolation

RoutAura applies user-specific filtering in its trip-related tools.

For example, saved-trip searches filter using the current user's ID. Searches for stops join the trips and stops tables but still restrict results to trips owned by that user. Retrieving a trip also passes the user ID into the trip service.

The agent's user context is populated from the authenticated request. The system also retrieves the user's profile, saved-trip information, and recent history to provide contextual information to the language model.

This is important because RoutAura is designed for multiple drivers. A driver's saved routes and history should not be treated as shared information across all users.

## 2.9 Authenticated Chat and Public Demo

The agent API is implemented in `backend/app/routers/agent.py`.

The authenticated endpoint is:

`POST /api/v1/agent/chat`

It requires a valid authenticated user, applies a rate limit of 100 requests per hour, and checks the incoming message through the moderation service. It then retrieves the user's location context and calls the agent with the user's conversation history and active route.

The same router provides:

`POST /api/v1/agent/demo-chat`

This endpoint does not require authentication. Instead, it applies an in-memory rate limit of 10 requests per IP address per hour. It also applies message moderation.

The demo uses a default geographic context of Hicksville, New York. It is designed to let visitors try route planning without providing the full functionality of a registered account. The endpoint intercepts responses indicating that a trip was saved and asks the visitor to create an account.

## 2.10 Language Model Provider Management

RoutAura implements an LLM provider manager in `backend/app/services/groq_client.py`.

The `LLMKeyRotator` class manages configured Groq and Gemini API keys. Groq is the primary provider tier, while Gemini acts as a fallback provider.

The manager maintains a list of candidate Groq chat models and attempts to retrieve the currently available models from the Groq API when possible. It filters out utility models and prioritizes selected chat models.

When a provider/model combination encounters a recognized rate-limit, capacity, or related service error, the manager marks that combination as temporarily exhausted and attempts another available combination.

The implementation uses a 60-second cooldown for exhausted combinations. Gemini fallback uses the configured model identifier `gemini-2.0-flash-lite`.

This approach is intended to improve service continuity when an individual API key or model becomes temporarily unavailable. It does not guarantee uninterrupted service if all configured provider combinations are exhausted.

# Part 3 — Compliance Retrieval, Embeddings, Database Architecture, and Backend Services

## 3.1 Overview of RoutAura's Retrieval Systems

RoutAura uses different retrieval approaches for different types of information. The distinction is important because the application does not rely on one universal retrieval-augmented generation (RAG) pipeline.

The main retrieval-related capabilities are:

1. CDL compliance retrieval, which uses text embeddings and PostgreSQL's pgvector extension.
2. Driver trip-history question answering, which currently retrieves structured information using SQL queries.
3. Saved-trip and stop searching, which uses SQL text matching.

These approaches serve different purposes. Compliance retrieval is designed to find relevant passages in official driving documents, while trip-history retrieval works with structured records belonging to an individual driver.

## 3.2 The CDL Compliance Knowledge Base

RoutAura includes a compliance assistant intended to help professional drivers find information about commercial driving rules and procedures.

The implementation is located primarily in:

- `backend/app/services/compliance_service.py`
- `backend/app/services/vector_service.py`

The compliance system is designed to retrieve information from stored documents rather than relying exclusively on the language model's pretrained knowledge.

Its subject areas include CDL requirements, inspections, air brakes, hours of service, railroad crossings, school bus procedures, emergency procedures, and cargo securement.

The agent prompt requires compliance-related questions to pass through the dedicated `check_compliance` tool.

## 3.3 Document Ingestion and Text Chunking

The compliance ingestion function is named `ingest_document`.

It accepts a PDF file path, jurisdiction, source name, document type, and database session.

The process has several stages:

1. Duplicate check: The system checks whether chunks from the same source and jurisdiction already exist in `compliance_chunks`.
2. PDF extraction: The pypdf library extracts text from individual PDF pages.
3. Text splitting: Extracted page text is divided into smaller chunks.
4. Embedding generation: Each chunk is converted into a numerical vector.
5. Database insertion: The original text and associated metadata are stored in PostgreSQL.

The text splitter uses a chunk size of 512 characters and an overlap of 50 characters. It prioritizes paragraph breaks, line breaks, sentence boundaries, and spaces when dividing text.

The overlap helps preserve some contextual continuity between neighboring chunks.

Each stored chunk includes fields for jurisdiction, source, chapter, section, page number, document type, and state.

The implementation currently assigns `None` to chapter and section during this ingestion process, while retaining the page number and other supplied metadata.

## 3.4 Embedding Generation

RoutAura's vector service initializes the FastEmbed library with the model:

`BAAI/bge-small-en-v1.5`

The `embed()` function accepts a text string and returns its numerical embedding as a list of floating-point values.

During compliance ingestion, the source name is prefixed to the chunk text before embedding. The original chunk content is stored separately in the database.

The same embedding function is used to convert a driver's compliance question into a vector during retrieval.

This allows the system to compare a question with stored document chunks based on semantic similarity rather than requiring an exact keyword match.

## 3.5 PostgreSQL and pgvector Storage

The repository includes a migration named `002_pgvector.sql`.

It enables PostgreSQL's vector extension and creates two vector-related tables:

- `trip_history_vectors`
- `compliance_chunks`

The `compliance_chunks` table stores the compliance document text, its embedding, and associated metadata.

Although the database migration creates a `trip_history_vectors` table, the current trip-history question-answering function retrieves information through SQL queries rather than vector similarity search. Whether the `trip_history_vectors` table is actively used elsewhere in the application remains unverified.

The embedding column is defined as `vector(384)`, matching the dimensionality expected by the configured embedding model.

The migration also creates an IVFFlat index using cosine-distance operations. This index is intended to support efficient similarity searches over stored embeddings.

The database therefore combines ordinary relational fields with vector representations of text.

## 3.6 Compliance Question Retrieval

The compliance retrieval function is named `query_compliance`.

Its process is:

1. Receive the driver's question and state.
2. Generate an embedding for the question.
3. Normalize the state to uppercase.
4. Search the `compliance_chunks` table using vector distance.
5. Include federal, general, and matching state-specific records.
6. Retrieve up to five relevant chunks by default.
7. Calculate similarity using one minus cosine distance.
8. Compare the best result with the configured confidence threshold.
9. Return either relevant source context or a message explaining that a specific answer could not be found.

The default similarity threshold is 0.70.

If no results are found, or the best result falls below the threshold, the system returns a message directing the driver to consult a supervisor or the official CDL manual.

When suitable results are found, the service formats the retrieved passages with source information. Available citation metadata includes the source document and page number. Although the database supports chapter and section fields, the current ingestion process assigns `None` to both fields.

The returned context instructs the language model to answer using the official manual material and finish with a source citation.

## 3.7 Why Compliance Retrieval Uses a Confidence Threshold

The compliance system deals with information that can affect professional driving safety and legal responsibilities.

A retrieval system should not automatically treat every nearest-neighbor result as a reliable answer.

RoutAura therefore applies a similarity threshold before returning document context for an answer.

This is a retrieval-confidence safeguard, not a guarantee that every returned answer is legally complete or correct. The similarity score measures how closely the embedding of the question matches stored text; it does not independently verify the legal interpretation of the retrieved passage.

If the system cannot find sufficiently relevant material, it is designed to communicate that limitation rather than inventing an answer from memory.

## 3.8 Driver Trip-History Question Answering

RoutAura also supports questions about a driver's previous trips and saved routes.

The implementation is in `backend/app/services/rag_service.py`, particularly the `answer_history_question` function.

Despite being described as a RAG pipeline, the current implementation retrieves its context using ordinary SQL queries rather than vector similarity search.

It retrieves:

- Up to the latest 20 trip-history records belonging to the user.
- The names of the user's saved trips.
- Trip names, launch dates, and recorded stop labels.
- Available mileage information.

The service converts these records into a textual context containing driver statistics, saved routes, and recent trip history.

It then sends the context and question to the configured language model through the provider manager.

The system prompt instructs the model to answer using only the supplied context. If the information is unavailable, the model should say so.

The response includes a `sources_used` count based on the number of retrieved history records.

This design gives the language model access to relevant structured driver information without requiring a semantic vector search for every history question.

## 3.9 Important Difference Between the Two Retrieval Systems

The compliance assistant and trip-history question-answering service should not be described as identical RAG implementations.

**CDL Compliance**

- Main data: Compliance document chunks.
- Retrieval method: Vector similarity.
- Embeddings: Yes.
- Storage: PostgreSQL with pgvector.
- Context: Retrieved manual passages.
- Main purpose: Find relevant driving rules.

**Trip-History Q&A**

- Main data: Driver trip records.
- Retrieval method: SQL queries.
- Embeddings: Not used in the current retrieval function.
- Storage: Relational trip-history tables.
- Context: Saved routes and history records.
- Main purpose: Answer questions about past trips.

## 3.10 Database Architecture

RoutAura uses relational database models defined in `backend/app/models.py`.

The current ORM models include UserProfile, Trip, Stop, TripHistory, LLMLog, and ApiUsage.

### 3.10.1 UserProfile

Stores profile information associated with an authenticated user, including:

- User identity
- First and last name
- Birthday
- City
- State
- ZIP code
- Full location
- Account role

### 3.10.2 Trip

Stores saved route information, including:

- Trip ID
- User ID
- Name
- Notes
- Creation and update timestamps
- Last-used timestamp
- Usage count
- Relationship to route stops and trip history

### 3.10.3 Stop

Represents an individual location within a trip. It stores:

- Stop ID
- Trip ID
- User ID
- Position
- Label
- Resolved address
- Latitude and longitude
- Optional note

Stops are associated with trips and ordered by their position.

### 3.10.4 TripHistory

Stores records of launched trips. Its fields include:

- User ID
- Optional trip ID
- Trip name
- Original input
- JSON representation of stops
- Launch timestamp
- Total mileage

### 3.10.5 LLMLog

Stores information about language-model operations, including:

- Model identifier
- Prompt version
- Input and output token counts
- Latency
- Success status
- Error message
- Optional user and run identifiers

### 3.10.6 ApiUsage

Tracks API request counts by API name and date. The geocoding service uses this model to track its daily request quota.

## 3.11 Trip Creation and Management

The trip service is implemented in `backend/app/services/trips_service.py`.

Its main responsibilities include creating, retrieving, listing, updating, deleting, and launching trips.

Trip creation begins by inserting a trip record and then creating its associated stop records.

Trip retrieval filters by both trip ID and user ID. Listing trips similarly restricts results to the current user and orders them by creation date.

Updating a trip can change its name, notes, or stops. When stops are replaced, the service removes the old stop records and creates new ones.

Deleting a trip removes the trip and its associated stop records.

Launching a trip creates a history snapshot, updates the trip's last-used timestamp and usage count, and attempts to calculate the route's total mileage.

## 3.12 Trip Launch History

When a driver launches a saved trip, the trip service creates a TripHistory record.

The system captures a snapshot of the stops as JSON. This preserves information about the route at the time it was launched, including labels, resolved addresses, coordinates, positions, and notes.

The trip service then calls the directions service to calculate total mileage. If mileage calculation fails, the history record receives a value of 0.0.

The resulting history record can later be used by the trip-history question-answering service.

## 3.13 Geocoding Service

RoutAura uses Google's Geocoding API through `backend/app/services/geocoding_service.py`.

The service accepts a textual location description and a user's geographic context.

It attempts to resolve the description into geographic coordinates and a formatted address.

The implementation includes a mapping of US states and their abbreviations. If a state is explicitly included in a location query, the service can use that state as the geographic bias instead of the user's registered location.

For ordinary local queries, it uses the user's configured city and state as geographic context.

The service also includes:

- Empty-query validation.
- Google Maps API key validation.
- HTTP request error handling.
- Daily usage tracking.
- A configured daily geocoding request limit of 1,300.

These mechanisms help control API usage and reduce unnecessary requests.

## 3.14 Directions and Route Statistics

The directions service is implemented in `backend/app/services/directions_service.py`.

It uses Google's Directions API to calculate route distance and duration.

The `calculate_route_stats` function accepts a list of stops containing latitude and longitude values. The first stop is treated as the origin, the last as the destination, and intermediate stops are supplied as waypoints.

When the API returns a successful result, the service adds the distance and duration values from all route legs.

It returns distance in miles and duration in minutes. If there are fewer than two stops or the API request fails, it returns N/A values.

The service also provides `calculate_route_miles`, which returns the total distance in miles as a numerical value. This function is used when recording trip-launch history.

# Part 4 — Frontend Architecture, Driver Experience, and Application Integration

## 4.1 Overview of the Frontend

RoutAura's frontend is a web application designed to make route planning conversational and accessible to professional drivers.

The frontend is implemented using React 18 and Vite. It uses Tailwind CSS for styling, React Router for navigation, Zustand for client-side state management, and Axios for communication with the backend.

The application is designed as a Progressive Web App (PWA), with a responsive interface that supports both mobile and desktop layouts.

The main frontend technologies include:

- React 18: Builds the application's interactive user interface.
- Vite: Provides the frontend development and production build environment.
- Tailwind CSS: Handles responsive styling and interface design.
- React Router: Manages navigation between application screens.
- Zustand: Maintains authentication, chat, trip, and notification state.
- Axios: Handles HTTP communication with the FastAPI backend.
- Leaflet and React-Leaflet: Display interactive route maps.
- Recharts: Supports graphical driving analytics.
- Supabase JavaScript Client: Manages authentication sessions in the browser.

The frontend source code is organized under `frontend/src`, with separate directories for screens, reusable components, API functions, stores, and utilities.

## 4.2 Main Application Screens

The application provides several primary screens.

### 4.2.1 Home Screen

The home screen acts as the driver's dashboard. It displays a personalized greeting, a prominent action for planning a new route, and information about previously saved trips.

It also calculates simple activity summaries from the available trip data, such as the number of saved stops and trips used during the previous week.

The home screen provides a starting point for accessing the main application features.

### 4.2.2 Chat Screen

The chat screen is the primary interface for interacting with RoutAura's AI agent.

Drivers can enter natural-language instructions such as:

- "Take me to the depot, then the school."
- "Find my usual Monday route."
- "Add the warehouse as the final stop."
- "What did I drive last week?"

The interface displays user messages and assistant responses as separate message bubbles.

It also includes suggested prompts to help drivers understand the types of requests the agent can process.

When the backend returns a route containing at least two stops, the frontend can display route information alongside the assistant's response and provide an option to preview the route.

### 4.2.3 Route Preview Screen

The preview screen displays the proposed route before the driver saves or launches it.

It combines a map with an ordered list of stops. Drivers can inspect the route, reorder stops, and remove stops.

The screen also supports saving a route or updating an existing trip when the preview was opened from an existing saved trip.

### 4.2.4 Trips Screen

The trips screen provides access to previously saved routes.

Drivers can inspect saved trip names, stop counts, and last-used dates. They can also open a trip, delete it, or launch its navigation directions.

The screen includes a search interface for locating saved routes.

The saved-route search bar uses local, case-insensitive substring matching against trip names and serialized stop information through the Zustand trip store. Despite the component's name, `SemanticSearchBar`, this frontend search does not use embeddings or semantic vector retrieval.

### 4.2.5 History Screen

The history screen displays previously recorded trips and includes a question-answering interface for asking natural-language questions about driving history.

Example questions include:

- "What route did I do last Friday?"
- "Have I been to Oak Avenue?"
- "How many stops does my morning run have?"
- "What was my most recent trip?"

The frontend sends these questions to the backend's `/api/v1/rag/query` endpoint.

### 4.2.6 Statistics Screen

The statistics screen provides a graphical view of driving-related information. The frontend includes Recharts for displaying analytics.

### 4.2.7 Account and Authentication Screens

The application also provides login, registration, account management, profile completion, and authentication callback screens.

An administrator dashboard is available to users whose account role is admin.

## 4.3 Frontend State Management

RoutAura uses Zustand to maintain shared application state.

The frontend uses the following Zustand stores:

- `authStore.js`
- `chatStore.js`
- `tripStore.js`
- `toastStore.js`

The authentication store manages the current user and authentication-related state.

The chat store manages conversation messages, conversation history, loading state, errors, pending route stops, and the most recently generated route.

The trip store manages saved trips, the currently selected trip, trip history, search results, and loading or error states.

The toast store provides application-wide notifications.

Using shared stores allows different screens and components to access application state without passing every value through multiple layers of React components.

## 4.4 Conversational Chat Workflow

The main conversational workflow is implemented through `ChatScreen.jsx`, `ChatInput.jsx`, and `chatStore.js`.

The process begins when the driver enters a message in the chat input.

The chat input component:

1. Reads the driver's text.
2. Removes unnecessary whitespace.
3. Prevents empty messages from being submitted.
4. Calls the chat store's message-sending function.
5. Clears the input after submission.

The chat store then adds the user message to the conversation and sends a request through the centralized API client.

The request includes:

- The new message.
- Previous conversation messages.
- The current route, if one exists.
- A browser-session identifier.

The backend processes the request using the LangChain agent described in Part 2.

When the response arrives, the frontend extracts the assistant's reply, route stops, distance, duration, and confirmation information.

If the backend returns a route requiring confirmation, the frontend avoids displaying it as a finalized route card.

If the backend returns a valid route containing at least two stops, the frontend stores it as the latest route and makes it available for preview.

This design separates the conversational interface from the backend reasoning and route-processing logic.

## 4.5 Conversation History and Current Route Context

The chat store maintains two related forms of conversation information.

The first is the message list used to render the visible conversation.

The second is the conversation history sent to the backend, represented as role-and-content messages.

The chat store also maintains the most recently generated route.

When another message is submitted, the frontend sends the current route to the backend as `current_route`.

This is important for conversational route modifications.

For example, after a driver requests a route from a depot to a school, they may ask the agent to add a warehouse as another stop.

The frontend can provide the existing route as context so that the backend can modify the current route instead of treating the new instruction as an unrelated request.

The chat store also generates a stable session identifier for the browser session and includes it in authenticated agent requests.

## 4.6 Voice Input and Speech Transcription

RoutAura supports voice input through a microphone button integrated into the chat input.

The implementation is located in:

- `frontend/src/components/VoiceInputButton.jsx`
- `backend/app/routers/voice.py`

The browser uses the MediaRecorder API to capture audio from the driver's microphone.

The frontend requests microphone access through `navigator.mediaDevices.getUserMedia()`.

It then records audio and collects the resulting audio chunks.

When recording stops, the frontend:

1. Stops the microphone tracks.
2. Combines the recorded audio chunks into a Blob.
3. Sends the audio to the backend transcription endpoint.
4. Receives the transcribed text.
5. Inserts the transcription into the chat input.

The backend endpoint is:

`POST /api/v1/voice/transcribe`

The endpoint uses Groq's Whisper integration with the model `whisper-large-v3`.

It temporarily writes the uploaded audio to a file, submits the file for transcription, and returns the recognized text.

The temporary file is deleted in the cleanup stage.

Voice input therefore acts as an alternative way to provide the same natural-language instructions supported by the text chat interface. It does not independently create or modify a route; the resulting transcription must still be submitted to the conversational agent.

## 4.7 City Autocomplete and Location Selection

RoutAura includes a city autocomplete component to help users enter their geographic information.

The frontend component communicates with:

`GET /api/v1/places/autocomplete`

The backend acts as a proxy for Google's Places Autocomplete API.

It accepts a city query and an optional US state abbreviation.

The backend:

1. Validates the input length.
2. Retrieves the Google Maps API key from server-side configuration.
3. Requests city predictions from Google.
4. Applies geographic bias using the selected state's approximate center.
5. Filters predictions to the selected state when a state is supplied.
6. Returns up to five matching city predictions.

The response contains the city name, formatted description, and Google Place ID.

This approach helps users select a city while keeping the Google Maps API key on the backend rather than exposing it in the browser.

## 4.8 Route Visualization

RoutAura uses Leaflet and React-Leaflet to display route previews.

The main implementation is located in `frontend/src/components/MapPreview.jsx`.

The component receives an ordered list of stops containing geographic coordinates.

It displays:

- A numbered marker for each stop.
- A popup containing the stop label and resolved address.
- A polyline connecting the stops in their supplied order.
- An automatically adjusted map view that attempts to include all stops.

The map uses OpenStreetMap tiles.

The route preview is a visual representation of the ordered stops. The polyline connects the stop coordinates directly; it should not be confused with a road-by-road navigation route calculated by Google Directions.

## 4.9 Editing and Reordering Stops

The route preview screen allows drivers to modify the proposed route before saving it.

The `StopList.jsx` component uses react-beautiful-dnd to support drag-and-drop reordering.

When a driver changes the order:

1. The frontend identifies the moved stop.
2. It inserts the stop at its new position.
3. It updates the position field for each stop.
4. It updates the route state in the preview screen.

Drivers can also remove individual stops.

This gives drivers direct control over the proposed route instead of requiring every adjustment to be made conversationally.

## 4.10 Saving Trips

The `SaveTripModal.jsx` component provides the interface for saving a route.

It allows the driver to enter a trip name and optional notes.

The frontend constructs a trip object containing:

- Trip name.
- Optional notes.
- Ordered stop labels.
- Resolved addresses.
- Coordinates.
- Optional stop notes.
- Stop positions.

It then calls the trip store's save function, which sends the information to the backend through the API client.

The backend creates the trip and associated stop records in the database.

After a successful save, the frontend updates its local trip state and displays a success notification.

## 4.11 External Navigation Integration

RoutAura provides navigation links that allow drivers to open their planned routes in external mapping applications.

The implementation is located in:

`frontend/src/utils/mapsLinks.js`

The utility supports:

- Google Maps directions URLs.
- Apple Maps directions URLs.
- iOS device detection.
- Opening the selected map link.

The Google Maps URL uses the first stop as the origin, the final stop as the destination, and intermediate stops as waypoints.

The Apple Maps URL similarly constructs directions using the ordered route stops.

The navigation mode is set to driving.

The application does not attempt to replace the full navigation functionality of Google Maps or Apple Maps. Instead, it prepares the route and transfers the driver to the external navigation application.

## 4.12 Centralized API Communication

RoutAura centralizes frontend-to-backend HTTP requests in:

`frontend/src/api/client.js`

The application uses an Axios instance configured with the backend API base URL.

The API client includes:

- A shared request timeout.
- Standard request headers.
- A request interceptor for authentication tokens.
- A response interceptor for handling expired sessions.

Before an authenticated request is sent, the request interceptor retrieves the current Supabase session and attaches its access token as a Bearer token.

If the token is not immediately available, the client briefly waits and checks the session again.

When the backend returns an HTTP 401 response, the response interceptor attempts to obtain the current Supabase session again and retry the original request.

If no valid session can be obtained, the frontend redirects the user to the login screen when appropriate.

The API client exposes functions for:

- Sending messages to the AI agent.
- Sending demo messages.
- Calculating route statistics.
- Asking trip-history questions.
- Creating, retrieving, updating, and deleting trips.
- Launching saved trips.
- Searching saved routes.
- Retrieving and managing trip history.
- Transcribing voice recordings.

This centralized design keeps HTTP and authentication handling separate from the individual screen components.

## 4.13 Authentication Integration

The frontend uses the Supabase JavaScript client.

The client is initialized in `frontend/src/supabaseClient.js`.

Its configuration enables session persistence, automatic token refresh, and detection of authentication information in the browser URL.

The authentication store and protected-route component help control access to authenticated screens.

The frontend and backend therefore share responsibility for authentication:

- Supabase manages the browser authentication session.
- The frontend attaches the access token to API requests.
- The backend validates the token through Supabase authentication.
- Backend route handlers use the authenticated user identity to scope data access.

This arrangement helps ensure that saved trips and driving history are associated with the correct account.

## 4.14 History Questions and Frontend RAG Integration

The history screen provides a separate interface for questions about previous trips.

When the driver submits a question, the frontend calls the `queryRAG` function in the centralized API client.

This sends a POST request to:

`/api/v1/rag/query`

The backend endpoint is implemented in `backend/app/routers/rag.py`.

It retrieves the authenticated user's ID and calls `answer_history_question()` in the RAG service.

The response contains an answer and a count of the retrieved history records used as sources.

The frontend displays the returned answer and can show how many source records were used.

## 4.15 End-to-End Driver Workflow

The main application experience can be summarized as follows:

1. The driver opens RoutAura and signs in.
2. The driver navigates to the chat screen.
3. The driver enters a route instruction using text or voice.
4. The frontend sends the message, conversation context, current route, and session identifier to the backend.
5. The LangChain agent interprets the instruction and selects the required tools.
6. The backend resolves locations and processes the requested route operations.
7. The backend returns a conversational response and route information.
8. The frontend displays the response and, when appropriate, a route preview option.
9. The driver reviews the route on the map and can reorder or remove stops.
10. The driver can save the route to the account.
11. The driver can launch the route in Google Maps or Apple Maps.
12. Trip activity can be recorded and later reviewed through the history screen.
13. The driver can ask natural-language questions about previous trips.

This workflow connects the conversational agent, geocoding services, relational database, route calculations, frontend state management, and external navigation applications.

# Part 5 — Deployment, Infrastructure, Monitoring, Limitations, and Future Improvements

## 5.1 Overview of the Deployment Architecture

RoutAura is designed as a full-stack cloud application consisting of a frontend, backend API, database, authentication provider, and several external AI and mapping services.

The project's README describes the following intended cloud deployment architecture:

- Vercel: Frontend hosting and edge delivery.
- Railway: Backend API hosting.
- Supabase: Authentication and PostgreSQL database hosting.
- Groq: Language-model inference and speech transcription.
- Google Gemini: Alternative language-model provider.
- Google Maps Platform: Geocoding, place autocomplete, and directions.

These services communicate through the frontend API client and backend service layer.

The architecture separates the user interface from the AI orchestration and data-processing logic. This allows the frontend and backend to be deployed and maintained independently.

## 5.2 Backend Runtime and Containerization

The backend is built with FastAPI and requires Python 3.12 or later, according to its project configuration.

The repository includes a Dockerfile that defines the backend container environment.

Its main steps are:

1. Start from the official Python 3.12 slim image.
2. Set `/app` as the working directory.
3. Copy the backend requirements file.
4. Install Python dependencies.
5. Copy the backend application into the container.
6. Expose port 8080.
7. Start the FastAPI application through Uvicorn.

The container starts the application using:

`uvicorn app.main:app --host 0.0.0.0 --port 8080`

Binding to 0.0.0.0 allows the application to accept connections through the container's network interface.

The Dockerfile provides a reproducible way to package the backend and its Python dependencies.

## 5.3 Backend Dependencies

The backend dependency configuration is maintained in `backend/pyproject.toml`.

Important dependencies include:

- FastAPI for API development.
- Uvicorn for running the ASGI application.
- SQLAlchemy for relational database operations.
- Supabase libraries for authentication and database integration.
- LangChain and provider integrations for agent orchestration.
- Groq libraries for model and transcription access.
- FastEmbed for generating text embeddings.
- pypdf for extracting text from PDF documents.
- SlowAPI for API rate limiting.
- Pydantic and pydantic-settings for validation and configuration.
- PostgreSQL drivers for database connectivity.

The project also declares additional packages for vector storage, machine learning, dataset processing, and retrieval-related functionality. However, the presence of a package in the dependency configuration does not necessarily mean that its associated functionality is actively used by the application.

## 5.4 Frontend Build and Development Environment

The frontend uses Vite as its development server and production build tool.

The frontend package configuration defines three main scripts:

- `npm run dev` starts the development server.
- `npm run build` creates the production frontend build.
- `npm run preview` serves the production build locally for inspection.

The Vite development configuration uses port 5173 and includes a development proxy for requests beginning with `/api`.

The development proxy forwards API requests to the configured local backend address.

The frontend also obtains its configured API base URL through the `VITE_API_BASE_URL` environment variable.

This allows the frontend to communicate with different backend environments without hardcoding the same API URL into every component.

## 5.5 Environment-Based Configuration

RoutAura uses environment variables to separate configuration and credentials from application source code.

The backend settings are defined in:

`backend/app/config.py`

The configuration includes:

**AI provider credentials**

- Groq API keys.
- Gemini API keys.

**Mapping services**

- Google Maps API key.

**Supabase**

- Supabase project URL.
- Supabase anonymous key.
- Supabase service-role key.

**Database**

- Database connection URL.

**Application behavior**

- Default city.
- Allowed CORS origins.
- Active prompt version.
- Documents directory.

The configuration class uses Pydantic Settings to load values from the environment and a local `.env` file.

The provider configuration supports multiple Groq and Gemini API keys. The settings properties remove empty values and duplicate keys while preserving their configured order.

Credentials should be supplied through the deployment environment or a protected local environment file. They should never be committed to the public source-code repository.

## 5.6 Application Startup and API Registration

The FastAPI application is initialized in:

`backend/app/main.py`

The application registers its routers under the `/api/v1` prefix.

These include:

- Agent endpoints.
- Trip-management endpoints.
- History endpoints.
- History question-answering endpoints.
- Administrative endpoints.
- Voice transcription endpoints.
- Authentication endpoints.
- Statistics endpoints.
- Places autocomplete endpoints.
- Directions endpoints.
- Compliance endpoints.

The application also configures CORS middleware using the allowed origins from its settings.

CORS controls which browser origins are permitted to communicate with the backend. The application enables credentials and allows the configured HTTP methods and headers.

During startup, the application calls SQLAlchemy's `Base.metadata.create_all()` against the configured database engine.

The application also registers handlers for request-validation errors, rate-limit errors, and unexpected exceptions.

A health endpoint is available at:

`GET /health`

It returns a simple status response that can be used to check whether the API process is responding.

## 5.7 API Rate Limiting

RoutAura uses SlowAPI to implement request-rate limiting.

The limiter is configured in:

`backend/app/rate_limit.py`

Its default key function identifies requests using the remote client address.

Individual endpoints can define their own limits. For example, the authenticated agent chat endpoint has a limit of 100 requests per hour, while the public demo chat endpoint has a separate limit of 10 requests per hour per IP address.

Rate limiting helps prevent excessive request volume and protects external services from unnecessary usage.

It does not replace authentication, authorization, or more comprehensive abuse-prevention measures.

## 5.8 Language Model Provider Resilience

RoutAura includes a provider-management layer designed to improve language-model availability when individual API keys, models, or external services encounter temporary failures.

The system supports multiple Groq API keys and model candidates, with Google Gemini configured as an alternative provider. The fallback model is `gemini-2.0-flash-lite`.

The provider manager can attempt alternative configured provider and model combinations when supported rate-limit or availability errors occur.

This mechanism is intended to reduce service interruptions, but it does not guarantee uninterrupted operation if all configured providers become unavailable.

The provider-selection and fallback implementation is described in detail in Part 2.

## 5.9 LLMOps Logging and Observability

RoutAura includes an LLM operations logging system.

The database contains an `llm_logs` table represented by the LLMLog model.

The system records information about model requests, including:

- Model identifier.
- Prompt version.
- Input token count.
- Output token count.
- Request latency.
- Success or failure status.
- Error information.
- Associated user or run information when available.

The agent execution layer uses a callback handler to record model-related information.

This provides a basis for examining model usage, performance, and failures.

The application also includes an `api_usage` model for tracking API usage by service and date.

These records can help developers understand how frequently external services are used and identify usage patterns.

## 5.10 Administrative Monitoring Dashboard

RoutAura includes an administrator dashboard protected by role-based access control.

The administrative metrics endpoint is:

`GET /api/v1/admin/metrics`

It is implemented in:

`backend/app/routers/admin_metrics.py`

The endpoint requires the `admin_required` authentication dependency.

The metrics include:

- Total language-model calls.
- Successful request count.
- Success rate.
- Average request latency.
- Total input tokens.
- Total output tokens.
- Daily call counts over the previous 30 days.
- Daily latency information.
- Token usage over time.
- Model usage distribution.
- Most active users.
- Recent failed requests.
- Recent raw log records.

The dashboard provides operational visibility into the AI features and helps administrators identify performance and reliability issues.

The endpoint also demonstrates how RoutAura combines application-level authorization with aggregated database queries.

## 5.11 Driving Statistics and Usage Analytics

RoutAura includes separate endpoints for user-facing driving statistics.

The statistics router provides:

`GET /api/v1/stats/summary`

and

`GET /api/v1/stats/daily`

The summary endpoint calculates information such as:

- Trips completed today.
- Trips completed during the previous seven days.
- Stops visited during those periods.
- Mileage accumulated during those periods.
- All-time trip count.
- All-time stop count.
- All-time recorded mileage.

The daily endpoint returns trip, stop, and mileage totals over a configurable number of days.

The default period is 30 days, and the endpoint accepts values between 1 and 365 days.

Both endpoints retrieve history records belonging to the authenticated user.

This allows the frontend to display driving activity without exposing another user's statistics.

## 5.12 Security and Data Isolation

RoutAura uses several layers of security.

### 5.12.1 Authentication

The application uses Supabase authentication. The frontend attaches the user's access token to protected backend requests, and the backend validates the token.

### 5.12.2 Role-Based Access Control

The backend checks a user's role for administrative operations. The `admin_required` dependency restricts protected administrative functionality to users with the appropriate role.

### 5.12.3 User-Scoped Database Queries

Trip and history operations generally include the authenticated user's ID in their database filters.

This is important because one driver's saved routes and history should not be accessible to another driver.

### 5.12.4 Server-Side API Credentials

Sensitive external-service credentials are loaded through backend configuration rather than being placed directly in frontend components.

### 5.12.5 Rate Limiting

Selected endpoints use request limits to reduce excessive usage.

### 5.12.6 CORS Configuration

The backend controls which browser origins can make cross-origin requests.

These mechanisms contribute to the application's security, although a complete production security assessment would also need to examine deployment secrets, database permissions, Supabase Row Level Security policies, logging practices, and external API restrictions.

## 5.13 Current Technical Limitations

RoutAura has several technical limitations and implementation details that should be considered when evaluating the application.

### 5.13.1 External Service Dependency

The application relies on Groq, Gemini, Google Maps, and Supabase. A failure or quota restriction affecting one of these services can reduce application functionality.

### 5.13.2 Geocoding Ambiguity

Place names are not always unique. A location may resolve to a different town or region than the driver intended. RoutAura includes clarification behavior for certain ambiguous-location situations, but geocoding results still require appropriate validation.

### 5.13.3 Language Model Variability

The agent relies on language-model output to interpret natural-language instructions and select tools. Its behavior can vary depending on the prompt, model, provider, and available context.

### 5.13.4 Search Limitations

SQL ILIKE matching and simple plural normalization are not equivalent to full semantic understanding. They can fail to retrieve a saved route when the driver's wording differs substantially from the stored text. The frontend `SemanticSearchBar` also uses local, case-insensitive substring matching against trip names and serialized stop information rather than embedding-based semantic retrieval.

### 5.13.5 History Retrieval Limitations

The current history question-answering implementation retrieves a limited set of recent history records. Questions that require information outside the retrieved context may not receive a complete answer.

### 5.13.6 Compliance Retrieval Limitations

The compliance assistant depends on the quality and coverage of the ingested documents, chunking strategy, embeddings, and similarity threshold. A relevant passage may not always be retrieved, and a high similarity score does not guarantee that the final interpretation is correct.

### 5.13.7 Route Visualization Limitations

The Leaflet preview connects stop coordinates with a visual polyline. It is not a full road-network navigation engine. Actual driving navigation is delegated to external map applications.

### 5.13.8 Deployment Configuration Differences

The README documents Vercel and Railway as the intended hosting platforms. The repository also contains a Dockerfile and a local Vite proxy configuration. These files do not independently verify every live deployment setting or prove that the current production services are operating.

### 5.13.9 Vector-Service Integration and Schema Discrepancies

The trip service calls vector-service methods such as `add_stop`, `add_trip`, `delete_stop`, `delete_trip`, and `add_history_entry` that are not defined in the current vector-service module. The backend semantic-search route also references vector-search functionality that requires further verification. Consequently, trip and stop vector search should not be presented as a verified operational feature.

There is also a difference between the initial SQL migration and the current SQLAlchemy model definitions. Some fields present in the current models are absent from the initial migration. This may reflect later schema changes applied outside that migration. The complete deployed database schema should be verified before assuming that the initial migration alone creates every current model field.

The database migration also creates a `trip_history_vectors` table, while the current trip-history question-answering function uses SQL queries rather than vector retrieval. Whether this table is actively used elsewhere in the application remains unverified.

## 5.14 Future Improvements

Several improvements could strengthen RoutAura's reliability, usability, and AI capabilities.

### 5.14.1 Improved Route Retrieval

Saved-route search could use a fully implemented semantic retrieval pipeline to identify routes based on meaning rather than relying primarily on text matching.

### 5.14.2 Expanded History Retrieval

The history question-answering service could support more flexible date ranges, larger retrieval windows, and more structured filters.

### 5.14.3 Improved Compliance Coverage

The compliance knowledge base could be expanded with additional authoritative documents and better metadata extraction, allowing more precise retrieval by jurisdiction, document type, and subject.

### 5.14.4 More Comprehensive Evaluation

The AI agent could be tested against a structured set of route-planning instructions, ambiguous place names, route modifications, compliance questions, and history questions.

### 5.14.5 Better Failure Recovery

The system could improve handling of external API failures, unavailable providers, incomplete geocoding results, and database connection problems.

### 5.14.6 Operational Monitoring

Additional monitoring could track tool-selection accuracy, geocoding failures, route modification errors, retrieval quality, and end-to-end response times.

### 5.14.7 Improved Accessibility

The voice interface and mobile experience could be expanded with clearer recording feedback, better accessibility support, and additional language options.

## 5.15 Overall System Architecture Summary

RoutAura combines a conversational AI agent with conventional backend services and external APIs.

Its architecture can be understood through five layers:

1. User Interface Layer: React screens and reusable components allow drivers to interact with the application through text, voice, maps, and route-management controls.
2. API Layer: FastAPI exposes authenticated endpoints for agent conversations, trip management, history, statistics, voice transcription, places, directions, and compliance.
3. AI Orchestration Layer: LangChain coordinates the language model, system prompts, tools, conversation context, and route operations.
4. Data and Retrieval Layer: PostgreSQL stores user profiles, trips, stops, history, and logs. The compliance knowledge base uses FastEmbed and pgvector for semantic retrieval.
5. External Services Layer: Groq, Gemini, Google Maps, Supabase, and external navigation applications provide model inference, transcription, geocoding, directions, authentication, and database hosting.

Together, these layers allow RoutAura to transform natural-language driving instructions into structured route operations while maintaining saved trips, user history, and a separate compliance knowledge base.

# Part 6 — Project Rationale, Design Decisions, and Practical Scenarios

## 6.1 Project Origin and Motivation

RoutAura originated from a real-world problem observed through the experience of a school bus driver in the project developer's family. The original idea came from conversations with the developer's father, who worked as a school bus driver and frequently discussed the repetitive administrative tasks involved in managing daily routes.

One recurring frustration was the process of entering multiple student pickup and drop-off locations. A typical route could involve approximately fifteen stops, requiring the driver to enter each location manually. When similar routes had to be prepared again, the driver often needed to repeat much of this data-entry process. This made route preparation unnecessarily repetitive and time-consuming.

These recurring complaints highlighted an opportunity to simplify how professional drivers interact with route-planning software. Rather than requiring drivers to navigate multiple screens and manually enter every stop, the idea was to create an application that could understand ordinary conversational instructions and translate them into structured route operations.

This led to the development of RoutAura, an agentic AI trip-planning application initially focused on school bus operators. The central idea was to allow drivers to describe their routes naturally, add or modify stops through conversation, save frequently used trips, and retrieve previously stored route information without repeatedly performing the same manual tasks.

The project subsequently expanded beyond basic route entry to include conversational route management, voice input, trip-history question answering, map previews, and a separate CDL compliance assistant.

The motivation behind RoutAura is therefore rooted in an observed practical problem: reducing repetitive administrative work and making everyday route management more convenient for professional drivers.

## 6.2 Key Design Decisions

Several design decisions shaped RoutAura's development and its approach to handling different types of driver requests.

- LLM Provider Fallback: RoutAura supports a fallback from Groq to Gemini so that language-model functionality can remain available when the primary provider encounters availability or service-related problems.
- Compliance Similarity Threshold: The compliance retrieval system uses a similarity threshold of 0.70 to filter retrieved document chunks. This provides a relevance safeguard, although similarity scores alone cannot guarantee the legal accuracy of an answer.
- SQL-Based Trip-History Retrieval: Trip-history questions use SQL queries because the information being requested is primarily structured data, such as saved trip names, recent history records, and trip statistics. Compliance questions require a different approach because they involve retrieving relevant passages from longer regulatory documents. This is why RoutAura uses vector-based retrieval for compliance information while retaining SQL-based retrieval for trip history.

## 6.3 Practical Driver Scenarios

The following scenarios demonstrate how RoutAura translates natural-language requests into application operations.

These scenarios are representative examples of intended driver interactions and are not presented as verbatim transcripts of actual application sessions.

### 6.3.1 Scenario 1: Creating a Route

Driver: "Create a morning route starting at Central High School, then stop at Oak Street, Pine Avenue, and Maple Road."

RoutAura: "I've processed your requested stops and prepared the route."

Relevant tools: `geocode_stop`, `save_trip`.

### 6.3.2 Scenario 2: Finding a Saved Trip

Driver: "Find my trip called Morning School Route."

RoutAura: "I found your saved trip. Here are its route details."

Relevant tools: `search_saved_trips`, `get_trip_by_id`.

### 6.3.3 Scenario 3: Modifying a Route

Driver: "Add the library as another stop on my current route."

RoutAura: "I've processed your requested change to the route stop."

Relevant tools: `geocode_stop`, `modify_route`.

### 6.3.4 Scenario 4: Asking a Compliance Question

Driver: "What are the federal hours-of-service requirements for commercial drivers?"

RoutAura: "I'll retrieve relevant information from the compliance documents and provide an answer with supporting references."

Relevant tool: `check_compliance`.

### 6.3.5 Scenario 5: Asking About Previous Trips

Driver: "How many trips have I completed recently?"

RoutAura: "I'll check your trip history and summarize the available records."

Relevant capability: SQL-based trip-history question answering.
