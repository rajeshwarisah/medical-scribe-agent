"""
Streamlit web UI for the medical scribe agent.

Provides an interactive web interface for testing the system.
"""

import streamlit as st
import json
from datetime import datetime

from src.graph import run_medical_scribe_pipeline
from src.asr.transcription import transcribe_audio_mock
from src.config import Config


# Page configuration
st.set_page_config(
    page_title="Medical Scribe Agent",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)


def display_disclaimer():
    """Display prominent disclaimer."""
    st.error("""
    ⚠️ **EDUCATIONAL DEMONSTRATION ONLY**

    This application is NOT a medical device and is NOT approved for clinical use.
    - Do NOT use for real patient care
    - All outputs are AI-generated and may contain errors
    - This is a teaching tool for learning LangGraph and agentic AI
    """)


def display_header():
    """Display page header."""
    st.title("🏥 Medical Scribe Agent")
    st.markdown("**AI-Powered Clinical Documentation with LangGraph**")
    st.markdown("---")
    display_disclaimer()


def sidebar_config():
    """Display sidebar configuration."""
    st.sidebar.title("⚙️ Configuration")

    # Show current config
    st.sidebar.subheader("Current Settings")
    st.sidebar.text(f"Provider: {Config.LLM_PROVIDER}")
    st.sidebar.text(f"Model: {Config.LLM_MODEL_NAME}")
    st.sidebar.text(f"Temperature: {Config.LLM_TEMPERATURE}")

    st.sidebar.markdown("---")

    # Input method selection
    st.sidebar.subheader("Input Method")
    input_method = st.sidebar.radio(
        "Choose input type:",
        ["Sample Dialogue", "Custom Text", "Audio File"]
    )

    return input_method


def display_sample_selection():
    """Display sample dialogue selection."""
    st.subheader("📋 Select Sample Dialogue")

    sample_options = {
        "Upper Respiratory Infection": "default",
        "Type 2 Diabetes Follow-up": "diabetes",
        "Acute Ankle Sprain": "ankle_sprain"
    }

    selected_name = st.selectbox(
        "Choose a sample case:",
        list(sample_options.keys())
    )

    scenario = sample_options[selected_name]

    # Show preview
    transcript = transcribe_audio_mock(scenario)

    with st.expander("Preview Transcript"):
        st.text(transcript)

    return transcript


def display_custom_text_input():
    """Display custom text input."""
    st.subheader("✍️ Enter Custom Conversation")

    st.info("""
    Enter a doctor-patient conversation in the format:
    ```
    Doctor: Hello, how can I help you?
    Patient: I have a cough.
    Doctor: How long have you had it?
    ```
    """)

    transcript = st.text_area(
        "Conversation Text:",
        height=300,
        placeholder="Doctor: Hello!\nPatient: Hi, I have a cough..."
    )

    return transcript


def display_audio_upload():
    """Display audio file upload interface."""
    st.subheader("🎤 Audio File Upload")

    st.info("""
    **Audio transcription is powered by OpenAI Whisper (running locally)**

    Supported formats: WAV, MP3, M4A, FLAC, OGG, WMA, AAC

    Note: First use will download the Whisper model (~150MB for base model)
    """)

    # Language selection
    language_options = {
        "English (recommended)": "en",
        "Auto-detect": None,
        "Spanish": "es",
        "French": "fr",
        "German": "de",
        "Chinese": "zh",
        "Japanese": "ja",
        "Hindi": "hi",
        "Arabic": "ar"
    }

    selected_language = st.selectbox(
        "Select audio language:",
        list(language_options.keys()),
        index=0,
        help="Choose 'English' for best results. Auto-detect may misidentify language."
    )

    language_code = language_options[selected_language]

    uploaded_file = st.file_uploader(
        "Choose an audio file",
        type=['wav', 'mp3', 'm4a', 'flac', 'ogg', 'wma', 'aac'],
        help="Upload a recording of a doctor-patient conversation"
    )

    if uploaded_file is not None:
        st.success(f"✓ File uploaded: {uploaded_file.name}")

        # Save uploaded file temporarily
        import tempfile
        import os
        from src.asr.transcription import transcribe_audio

        with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(uploaded_file.name)[1]) as tmp_file:
            tmp_file.write(uploaded_file.getvalue())
            audio_path = tmp_file.name

        # Show audio player
        st.audio(uploaded_file)

        # Transcribe button
        if st.button("🎯 Transcribe Audio", type="primary"):
            # Create a status container for live updates
            status = st.status("Transcribing audio...", expanded=True)

            try:
                with status:
                    st.write("🔄 Loading Whisper model...")
                    st.info("💡 **Tip:** Check your terminal for detailed progress!")

                    # Show file info
                    file_size = os.path.getsize(audio_path) / (1024 * 1024)  # MB
                    st.write(f"📁 File: {uploaded_file.name} ({file_size:.1f} MB)")

                    st.write("🎤 Processing audio...")
                    st.warning("⏳ This may take 30-120 seconds depending on file length")

                    # Transcribe with selected language
                    transcript = transcribe_audio(audio_path, model_size="base", language=language_code)
                    st.session_state['transcribed_audio'] = transcript

                    # Clean up temp file
                    os.unlink(audio_path)

                    st.write("✅ Transcription complete!")
                    status.update(label="✓ Transcription successful!", state="complete")

                st.success(f"✓ Generated {len(transcript)} characters of text")
                with st.expander("View Transcript", expanded=True):
                    st.text_area("Transcript", transcript, height=200)

                return transcript

            except Exception as e:
                status.update(label="❌ Transcription failed", state="error")
                st.error(f"Error: {str(e)}")
                if os.path.exists(audio_path):
                    os.unlink(audio_path)
                return None

        # Return previous transcription if exists
        if 'transcribed_audio' in st.session_state:
            return st.session_state['transcribed_audio']

    return None


def display_results(result):
    """Display pipeline results in tabs."""
    if result.error:
        st.error(f"❌ Error: {result.error}")
        return

    # Create tabs for different result sections
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "📄 Transcript",
        "🔍 Extracted Data",
        "📋 SOAP Note",
        "✓ Consistency Check",
        "📊 Execution Log"
    ])

    # Tab 1: Transcript
    with tab1:
        st.subheader("Transcript")
        if result.transcript:
            st.text_area(
                "Cleaned Transcript:",
                value=result.transcript,
                height=300,
                disabled=True
            )
        else:
            st.info("No transcript available")

    # Tab 2: Extracted Data
    with tab2:
        st.subheader("Extracted Clinical Information")

        if result.encounter:
            enc = result.encounter

            # Chief Complaint
            if enc.chief_complaint:
                st.markdown("**Chief Complaint:**")
                st.write(enc.chief_complaint)
                st.markdown("---")

            # Demographics
            if enc.demographics:
                st.markdown("**Patient Demographics:**")
                demo = enc.demographics
                if demo.age:
                    st.write(f"Age: {demo.age}")
                if demo.sex:
                    st.write(f"Sex: {demo.sex}")
                st.markdown("---")

            # Symptoms
            if enc.symptoms:
                st.markdown(f"**Symptoms ({len(enc.symptoms)}):**")
                for symptom in enc.symptoms:
                    st.write(f"• **{symptom.name}**")
                    if symptom.severity:
                        st.write(f"  - Severity: {symptom.severity}")
                    if symptom.duration:
                        st.write(f"  - Duration: {symptom.duration}")
                    if symptom.description:
                        st.write(f"  - Description: {symptom.description}")
                st.markdown("---")

            # Vital Signs
            if enc.vital_signs:
                st.markdown(f"**Vital Signs ({len(enc.vital_signs)}):**")
                for vs in enc.vital_signs:
                    st.write(f"• {vs.name}: **{vs.value}**")
                st.markdown("---")

            # Diagnoses
            if enc.diagnoses:
                st.markdown(f"**Diagnoses ({len(enc.diagnoses)}):**")
                for dx in enc.diagnoses:
                    status = f" ({dx.status})" if dx.status else ""
                    st.write(f"• **{dx.condition}**{status}")
                    if dx.notes:
                        st.write(f"  - Notes: {dx.notes}")
                st.markdown("---")

            # Medications
            if enc.medications:
                st.markdown(f"**Medications ({len(enc.medications)}):**")
                for med in enc.medications:
                    st.write(f"• **{med.name}**")
                    if med.dosage:
                        st.write(f"  - Dosage: {med.dosage}")
                    if med.frequency:
                        st.write(f"  - Frequency: {med.frequency}")
                    if med.indication:
                        st.write(f"  - Indication: {med.indication}")
                st.markdown("---")

            # Test Orders
            if enc.test_orders:
                st.markdown(f"**Tests Ordered ({len(enc.test_orders)}):**")
                for test in enc.test_orders:
                    st.write(f"• {test.test_name}")
                    if test.reason:
                        st.write(f"  - Reason: {test.reason}")
                st.markdown("---")

            # Follow-up
            if enc.follow_up:
                st.markdown("**Follow-up:**")
                if enc.follow_up.timeframe:
                    st.write(f"• Timeframe: {enc.follow_up.timeframe}")
                if enc.follow_up.reason:
                    st.write(f"• Reason: {enc.follow_up.reason}")

            # Show raw JSON in expander
            with st.expander("View Raw JSON"):
                st.json(enc.model_dump())

        else:
            st.info("No extracted data available")

    # Tab 3: SOAP Note
    with tab3:
        st.subheader("SOAP Note")

        if result.soap_note:
            soap = result.soap_note

            st.markdown("### SUBJECTIVE")
            st.write(soap.subjective)

            st.markdown("### OBJECTIVE")
            st.write(soap.objective)

            st.markdown("### ASSESSMENT")
            st.write(soap.assessment)

            st.markdown("### PLAN")
            st.write(soap.plan)

            # Download button
            soap_text = soap.to_formatted_string()
            st.download_button(
                label="📥 Download SOAP Note",
                data=soap_text,
                file_name=f"soap_note_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt",
                mime="text/plain"
            )

        else:
            st.info("No SOAP note available")

    # Tab 4: Consistency Check
    with tab4:
        st.subheader("Consistency Check Results")

        if result.consistency_report:
            report = result.consistency_report

            # Overall status
            if report.is_consistent:
                st.success("✅ SOAP note is consistent with extracted data")
            else:
                st.warning("⚠️ Consistency issues detected")

            # Issues
            if report.issues_found:
                st.markdown(f"**Issues Found ({len(report.issues_found)}):**")
                for i, issue in enumerate(report.issues_found, 1):
                    st.write(f"{i}. {issue}")

            # Recommendations
            if report.recommendations:
                st.markdown(f"**Recommendations ({len(report.recommendations)}):**")
                for i, rec in enumerate(report.recommendations, 1):
                    st.write(f"{i}. {rec}")

            # Revision status
            if report.was_revised:
                st.info("📝 The SOAP note was automatically revised based on these findings")

        else:
            st.info("No consistency check performed")

    # Tab 5: Execution Log
    with tab5:
        st.subheader("Execution Log")

        if result.logs:
            st.markdown(f"**Total steps: {len(result.logs)}**")

            for log in result.logs:
                with st.expander(f"{log['agent']}: {log['action']}"):
                    st.text(f"Timestamp: {log['timestamp']}")
                    st.text(f"Agent: {log['agent']}")
                    st.text(f"Action: {log['action']}")
                    if log.get('details'):
                        st.json(log['details'])

        else:
            st.info("No execution logs available")


def main():
    """Main Streamlit app."""
    display_header()

    # Sidebar
    input_method = sidebar_config()

    # Get input based on method
    transcript = None

    if input_method == "Sample Dialogue":
        transcript = display_sample_selection()

    elif input_method == "Custom Text":
        transcript = display_custom_text_input()

    elif input_method == "Audio File":
        transcript = display_audio_upload()

    # Process button
    if transcript:
        if st.button("🚀 Run Medical Scribe Pipeline", type="primary", use_container_width=True):
            # Create a status container for live updates
            status = st.status("Running Medical Scribe Pipeline...", expanded=True)

            try:
                with status:
                    st.write("🔄 Starting multi-agent pipeline...")
                    st.info("💡 **Tip:** Check your terminal for detailed step-by-step progress!")
                    st.write("")
                    st.write("📝 **Pipeline Steps:**")
                    st.write("1. Process Transcript")
                    st.write("2. Extract Clinical Information (30-60s)")
                    st.write("3. Generate SOAP Note (30-60s)")
                    st.write("4. Verify Consistency (20-40s)")
                    st.write("")
                    st.warning("⏳ Total time: ~2-3 minutes with Qwen 2.5 7B")
                    st.write("")
                    st.write("🤖 Processing...")

                    # Run pipeline
                    result = run_medical_scribe_pipeline(input_text=transcript)

                    st.write("✅ All steps completed!")
                    status.update(label="✓ Pipeline completed successfully!", state="complete")

                # Display results
                st.success("✅ Medical scribe pipeline finished!")
                st.markdown("---")
                display_results(result)

            except Exception as e:
                status.update(label="❌ Pipeline failed", state="error")
                st.error(f"❌ Error: {str(e)}")
                import traceback
                with st.expander("Error Details"):
                    st.code(traceback.format_exc())

    # Footer
    st.markdown("---")
    st.markdown("""
    <div style='text-align: center; color: gray;'>
        <small>
        Medical Scribe Agent - LangGraph Workshop Demo<br>
        Educational Use Only • Not for Clinical Use<br>
        Built with LangGraph, Streamlit, and Claude/GPT
        </small>
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    # Validate config before running
    try:
        Config.validate()
        main()
    except ValueError as e:
        st.error(f"""
        ❌ **Configuration Error**

        {str(e)}

        Please check your `.env` file and ensure:
        1. LLM_PROVIDER is set (anthropic or openai)
        2. Corresponding API key is provided
        3. LLM_MODEL_NAME is set
        """)
