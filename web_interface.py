#!/usr/bin/env python3
"""
AI Protein Design Pipeline - Web Interface
A comprehensive web application for users to input data, run the pipeline, and visualize results.
"""

import os
import json
import uuid
import shutil
import subprocess
from datetime import datetime
from flask import Flask, render_template, request, jsonify, redirect, url_for, flash
from werkzeug.utils import secure_filename
import yaml

app = Flask(__name__)
app.secret_key = 'protein_design_secret_key_2024'
app.config['UPLOAD_FOLDER'] = 'user_data'
app.config['MAX_CONTENT_LENGTH'] = 100 * 1024 * 1024  # 100MB max file size
app.config['RESULTS_FOLDER'] = 'user_results'

# Ensure directories exist
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs(app.config['RESULTS_FOLDER'], exist_ok=True)

class ProteinDesignPipeline:
    """Handles the protein design pipeline execution"""

    def __init__(self, user_id):
        self.user_id = user_id
        self.user_dir = os.path.join(app.config['RESULTS_FOLDER'], user_id)
        self.status_file = os.path.join(self.user_dir, 'pipeline_status.json')
        os.makedirs(self.user_dir, exist_ok=True)

    def update_status(self, status, progress=0, message=""):
        """Update pipeline execution status"""
        status_data = {
            'status': status,
            'progress': progress,
            'message': message,
            'timestamp': datetime.now().isoformat()
        }

        with open(self.status_file, 'w') as f:
            json.dump(status_data, f)

    def run_pipeline(self, config_data):
        """Execute the complete protein design pipeline"""
        try:
            self.update_status('running', 0, 'Starting pipeline...')

            # Save configuration
            config_file = os.path.join(self.user_dir, 'config.yaml')
            with open(config_file, 'w') as f:
                yaml.dump(config_data, f)

            self.update_status('running', 10, 'Configuration saved')

            # Run data collection
            self.update_status('running', 20, 'Collecting data...')
            self.run_data_collection(config_data)

            # Run data preprocessing
            self.update_status('running', 30, 'Preprocessing data...')
            self.run_data_preprocessing(config_data)

            # Train model
            self.update_status('running', 40, 'Training model...')
            self.run_model_training(config_data)

            # Generate sequences
            self.update_status('running', 60, 'Generating sequences...')
            self.run_sequence_generation(config_data)

            # Predict structures
            self.update_status('running', 70, 'Predicting structures...')
            self.run_structure_prediction(config_data)

            # Run docking analysis
            self.update_status('running', 80, 'Running docking analysis...')
            self.run_docking_analysis(config_data)

            # Analyze stability
            self.update_status('running', 90, 'Analyzing stability...')
            self.run_stability_analysis(config_data)

            # Generate reports and visualizations
            self.update_status('running', 95, 'Generating reports...')
            self.run_reporting(config_data)

            self.update_status('completed', 100, 'Pipeline completed successfully!')

        except Exception as e:
            self.update_status('error', 0, f'Pipeline failed: {str(e)}')

    def run_data_collection(self, config):
        """Run data collection script"""
        cmd = ['python', 'scripts/data_collection.py', '--config', os.path.join(self.user_dir, 'config.yaml')]
        subprocess.run(cmd, cwd='.', check=True, capture_output=True)

    def run_data_preprocessing(self, config):
        """Run data preprocessing script"""
        cmd = ['python', 'scripts/data_preprocessing.py', '--config', os.path.join(self.user_dir, 'config.yaml')]
        subprocess.run(cmd, cwd='.', check=True, capture_output=True)

    def run_model_training(self, config):
        """Run model training script"""
        cmd = ['python', 'scripts/train_model.py', '--config', os.path.join(self.user_dir, 'config.yaml')]
        subprocess.run(cmd, cwd='.', check=True, capture_output=True)

    def run_sequence_generation(self, config):
        """Run sequence generation script"""
        cmd = ['python', 'scripts/sequence_generation.py', '--config', os.path.join(self.user_dir, 'config.yaml')]
        subprocess.run(cmd, cwd='.', check=True, capture_output=True)

    def run_structure_prediction(self, config):
        """Run structure prediction script"""
        cmd = ['python', 'scripts/structure_prediction.py', '--config', os.path.join(self.user_dir, 'config.yaml')]
        subprocess.run(cmd, cwd='.', check=True, capture_output=True)

    def run_docking_analysis(self, config):
        """Run docking analysis script"""
        cmd = ['python', 'scripts/docking.py', '--config', os.path.join(self.user_dir, 'config.yaml')]
        subprocess.run(cmd, cwd='.', check=True, capture_output=True)

    def run_stability_analysis(self, config):
        """Run stability analysis script"""
        cmd = ['python', 'scripts/stability_analysis.py', '--config', os.path.join(self.user_dir, 'config.yaml')]
        subprocess.run(cmd, cwd='.', check=True, capture_output=True)

    def run_reporting(self, config):
        """Run reporting script"""
        cmd = ['python', 'scripts/reporting.py', '--config', os.path.join(self.user_dir, 'config.yaml')]
        subprocess.run(cmd, cwd='.', check=True, capture_output=True)

@app.route('/')
def index():
    """Main page with pipeline interface"""
    return render_template('index.html')

@app.route('/submit', methods=['POST'])
def submit_job():
    """Handle pipeline job submission"""
    try:
        # Generate unique user ID
        user_id = str(uuid.uuid4())[:8]

        # Get form data
        target_protein = request.form.get('target_protein', '')
        target_function = request.form.get('target_function', '')
        sequence_input = request.form.get('sequence_input', '')
        constraints = request.form.get('constraints', '')

        # Handle file uploads
        uploaded_files = []
        if 'data_files' in request.files:
            files = request.files.getlist('data_files')
            for file in files:
                if file.filename:
                    filename = secure_filename(file.filename)
                    file_path = os.path.join(app.config['UPLOAD_FOLDER'], f"{user_id}_{filename}")
                    file.save(file_path)
                    uploaded_files.append(file_path)

        # Create configuration
        config_data = {
            'user_id': user_id,
            'target_protein': target_protein,
            'target_function': target_function,
            'sequence_input': sequence_input,
            'constraints': constraints,
            'uploaded_files': uploaded_files,
            'num_sequences': int(request.form.get('num_sequences', 10)),
            'model_type': request.form.get('model_type', 'ProteinVAE'),
            'training_epochs': int(request.form.get('training_epochs', 50)),
            'output_dir': os.path.join(app.config['RESULTS_FOLDER'], user_id)
        }

        # Create pipeline instance and start execution
        pipeline = ProteinDesignPipeline(user_id)

        # Run pipeline in background (for demo, we'll run it synchronously)
        # In production, use threading or celery for background processing
        pipeline.run_pipeline(config_data)

        return redirect(url_for('results', user_id=user_id))

    except Exception as e:
        flash(f'Error submitting job: {str(e)}')
        return redirect(url_for('index'))

@app.route('/results/<user_id>')
def results(user_id):
    """Display results for a specific job"""
    user_dir = os.path.join(app.config['RESULTS_FOLDER'], user_id)
    status_file = os.path.join(user_dir, 'pipeline_status.json')

    if not os.path.exists(status_file):
        flash('Job not found')
        return redirect(url_for('index'))

    with open(status_file, 'r') as f:
        status_data = json.load(f)

    # Get results files if pipeline completed
    results_files = []
    if status_data['status'] == 'completed':
        results_dir = os.path.join(user_dir, 'scripts', 'results')
        if os.path.exists(results_dir):
            for root, dirs, files in os.walk(results_dir):
                for file in files:
                    rel_path = os.path.relpath(os.path.join(root, file), results_dir)
                    results_files.append({
                        'name': file,
                        'path': rel_path,
                        'type': file.split('.')[-1] if '.' in file else 'unknown'
                    })

    return render_template('results.html',
                         user_id=user_id,
                         status=status_data,
                         results_files=results_files)

@app.route('/api/status/<user_id>')
def api_status(user_id):
    """API endpoint for checking pipeline status"""
    status_file = os.path.join(app.config['RESULTS_FOLDER'], user_id, 'pipeline_status.json')

    if not os.path.exists(status_file):
        return jsonify({'error': 'Job not found'}), 404

    with open(status_file, 'r') as f:
        status_data = json.load(f)

    return jsonify(status_data)

@app.route('/api/download/<user_id>/<path:filename>')
def download_file(user_id, filename):
    """Download results files"""
    results_dir = os.path.join(app.config['RESULTS_FOLDER'], user_id, 'scripts', 'results')
    file_path = os.path.join(results_dir, filename)

    if not os.path.exists(file_path):
        flash('File not found')
        return redirect(url_for('results', user_id=user_id))

    return send_from_directory(results_dir, filename, as_attachment=True)

@app.route('/visualization/<user_id>')
def visualization(user_id):
    """Interactive visualization page"""
    return render_template('visualization.html', user_id=user_id)

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=8000)