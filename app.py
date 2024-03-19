from flask import Flask, request, jsonify, render_template, send_file,send_from_directory
from logistic_regression import model
import os
import numpy as np
print(os.path.abspath('ratings.csv'))
app = Flask(__name__)

@app.route('/templates/index.html', methods=['GET'])
def render():
    return render_template('index.html')

@app.route('/csv/ratings.csv', methods=['GET'])
def get_csv():
    # Replace 'path/to/your/csv/file.csv' with the actual path to your CSV file
    csv_path = 'csv/ratings.csv'
    

    # Send the CSV file to the client
    return send_file(csv_path, as_attachment=True)
@app.route('/images/<filename>')
def serve_image(filename):
    # Define the folder containing the images
    image_folder = 'images'
    
    # Construct the full path to the requested image
    image_path = os.path.join(image_folder, filename)
    
    # Check if the requested image exists
    if os.path.isfile(image_path):
        # Serve the image file
        return send_from_directory(image_folder, filename)
    else:
        # Return a 404 error if the image does not exist
        return 'Image not found', 404
@app.route('/templates/index.html', methods=['POST'])
def predict():
    data = request.json  # Assuming input is sent as JSON
    user_input = data['input']  # Assuming input is in a field called 'input'
    print(user_input)
    user_input = np.array(user_input).astype(float)
    user_input = np.reshape(user_input, (-1, 22))
    # Call your model function to process the input
    result = model.predict(user_input)
    result_prob = model.predict_proba(user_input)
    result = result.tolist()
    # Using list comprehension
    result_prob = [item for sublist in result_prob for item in sublist]

    # result_prob = result_array.tolist()
    # Return the result as JSON
    return jsonify({'result': result, 'result_prob' : result_prob})


if __name__ == '__main__':
    app.run(debug=False, port=5500)  # Run the Flask app
